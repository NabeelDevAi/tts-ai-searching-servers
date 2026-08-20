from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from django.core.paginator import Paginator

import logging
import json
import re
# import pymysql
from math import ceil

from utils import preprocess, filter_fatwa_results_openai, filter_fatwa_results_openai_prompt, generate_vectors_openai
# from .model_chunks import FatwaChunk

# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from pinecone import Pinecone
import config

from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

from functools import wraps
from rest_framework.throttling import ScopedRateThrottle

logging.basicConfig(
    filename='app.log',
    filemode='a',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)

embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY_FATWA_SEARCH)
pc = Pinecone(api_key=config.PINECONE_API_KEY)
index = pc.Index(config.FATWA_SEARCH_INDEX_NAME)
vector_store = PineconeVectorStore(index=index, embedding=embeddings)


def sanitize_query_input(query, max_length=300):
    """
    Sanitizes and validates the input query.
    - Strips whitespace
    - Removes dangerous characters
    - Limits max length
    """
    if not isinstance(query, str):
        return None

    query = query.strip()
    
    # Reject empty after stripping
    if not query:
        return None

    # Enforce max length
    query = query[:max_length]

    # Remove suspicious characters (e.g., prompt injection or encoding abuse)
    # Allows letters, numbers, spaces, basic punctuation
    query = re.sub(r"[^\w\s.,!?@#()\-+=:/']", "", query)

    return query

def pinecone_search_view(request):
    query = request.GET.get('query')
    results = []

    if query:
        try:
            query_vector = generate_vectors_openai(query)
            
            response = index.query(
                vector=query_vector,
                top_k=20,
                include_metadata=True,
                reranker="bge-reranker-large"
            )

            matches = response.get("matches", [])

            if matches:
                scores = [m['score'] for m in matches]
                min_score = min(scores)
                max_score = max(scores)

                percentages = [
                    100 if max_score == min_score else int((s - min_score) / (max_score - min_score) * 100)
                    for s in scores
                ]

                for i, match in enumerate(matches):
                    metadata = match.get("metadata", {})
                    results.append({
                        "text": metadata.get("text", ""),
                        "score": round(match.get("score", 0), 4),
                        "percentage": percentages[i],
                        "id": metadata.get("fatwa_id"),
                        "title": metadata.get("title"),
                        "pdf_url": metadata.get("pdf_url"),
                    })

        except Exception as e:
            logging.error(f"Search error: {e}", exc_info=True)

    return render(request, 'search_fatwa.html', {'results': results, 'query': query})

def require_api_key(view_func):
    @wraps(view_func)
    def wrapped_view(request, *args, **kwargs):
        key = request.headers.get("X-Auth-Signature")
        logging.info(f"Key = {key}")
        if not key == config.X_Auth_Signature:
            return Response({"error": "Unauthorized"}, status=401)
        return view_func(request, *args, **kwargs)
    return wrapped_view

@api_view(['POST'])
@require_api_key
def pinecone_search_api(request):
    """
    Pinecone Fatwa Search API
    -------------------------
    This API endpoint allows users to search the Fatwa index using Pinecone vector search and OpenAI embeddings.
    It includes re-ranking using a cross-encoder model and supports pagination.
    """
    logging.info("----------------------------------- NEW SEARCH REQUEST -----------------------------------")
    
    raw_query = request.data.get('query', None)
    query = sanitize_query_input(raw_query)
    results = []
    overall_score_threshold = 30

    if not query:
        logging.warning("❌ Invalid or empty query after sanitization.")
        return Response({'error': 'Invalid or empty query provided.'}, status=400)

    try:
        logging.info(f"🔍 Starting search for query: '{query}'")

        # === Step 2: Perform similarity search ===
        raw_results = vector_store.similarity_search_with_relevance_scores(query, k=50)
        logging.info(f"🔎 Vector search completed. {len(raw_results)} raw results retrieved.")

        if not raw_results:
            logging.warning("⚠️ No results retrieved from Pinecone search.")
            return Response({
                'results': [],
                'query': query,
            }, status=200)

        chunk_size = 10
        found_filtered_ids = []
        chunk_count = len(raw_results) // chunk_size + (1 if len(raw_results) % chunk_size != 0 else 0)

        for i in range(chunk_count):
            start = i * chunk_size
            end = start + chunk_size
            chunk = raw_results[start:end]
            
            # Prepare documents for this chunk
            documents_with_metadata = [
                {
                    'text': doc.page_content,
                    'metadata': doc.metadata,
                    'original_score': score
                }
                for doc, score in chunk
            ]

            logging.info(f"🔄 Filtering chunk {i+1}/{chunk_count} (Docs {start}-{end})")

            # Prepare prompt for this chunk
            prompt = filter_fatwa_results_openai_prompt(documents_with_metadata, query)

            # Call OpenAI to filter
            filtered_ids = filter_fatwa_results_openai(prompt)
            logging.info(f"🧲 Filtered IDs from chunk {i+1}: {filtered_ids}")

            if filtered_ids:
                found_filtered_ids = [start + fid for fid in filtered_ids]  # Adjust index to global ID
                break  # Stop after first match
        
        documents_with_metadata = [
            documents_with_metadata[i] for i in found_filtered_ids if 0 <= i < len(documents_with_metadata)
        ]
        
        logging.info(f"Documents with metadata: {documents_with_metadata}")

        if not documents_with_metadata:
            logging.warning("⚠️ All results below score threshold (5). Returning empty.")
            results = []
        else:
            scores_only = [r['original_score'] for r in documents_with_metadata]

            percentages = [int(s * 100) for s in scores_only]

            for i, r in enumerate(documents_with_metadata):
                r['percentage'] = percentages[i]

            results_with_percentage = [
                {
                    'text': r['text'],
                    'score': round(r['original_score'], 4),
                    'percentage': r['percentage'],
                    'id': int(r['metadata'].get('fatwa_id', None)),
                    'title': r['metadata'].get('title', None),
                    'pdf_url': r['metadata'].get('pdf_url', None),
                }
                for r in documents_with_metadata
            ]
            
            # logging.info(f"Results with Percentage: {results_with_percentage}")

            logging.info(f"🎯 Highest score percentage: {max(percentages)}")

            # === Step 6: Pagination & Filtering ===
            if max(percentages) > overall_score_threshold:
                filtered_results = [
                    r for r in results_with_percentage if r['percentage'] > overall_score_threshold
                ]
                results = filtered_results
            else:
                results = results_with_percentage[:5]
                logging.info("🔝 Max score under threshold; returning top 2 results only.")
                
            logging.info(f"Results count: {len(results)}")
            # logging.info(f"Results: {results}")

    except Exception as e:
        logging.error(f"❗ Internal error occurred: {str(e)}", exc_info=True)
        return Response({'error': 'An internal server error occurred. Please try again later.'}, status=500)

    # === Step 7: Final Response ===
    return Response({
        'results': results,
        'query': query
    }, status=200)



@api_view(["POST"])
def create_fatwa_chunks_api(request):
    input_text = request.data.get("text_input", "")
    chunks = []

    # Step 1: Raw splitting
    delimiter = "\n"
    raw_chunks = [chunk.strip() for chunk in input_text.split(delimiter) if chunk.strip()]

    # Step 2: Merge bracketed chunks into previous and mark as garbage
    cleaned_chunks = []
    bracket_pattern = re.compile(r"^\([^()]*\)$")

    for chunk in raw_chunks:
        if bracket_pattern.match(chunk):
            if cleaned_chunks:
                cleaned_chunks[-1] += " " + chunk  # append to previous
                cleaned_chunks.append({"text": chunk, "is_garbage": True})  # store this as garbage
            else:
                # no previous chunk, still append as garbage alone
                cleaned_chunks.append({"text": chunk, "is_garbage": True})
        else:
            cleaned_chunks.append(chunk)

    # Step 3: Garbage marking based on patterns
    def is_garbage(chunk: str) -> bool:
        chunk = chunk.strip()

        garbage_patterns = [
            "<",
            "الصَّوَابِ",
            "ِ اَللّٰھُمَّ ھِدَایَۃَ الْحَقِّ وَالصَّوَابِ",
            "عصبہ",
            "ــــ",
            "وَاللہُ اَعْلَمُ عَزَّوَجَلَّ",
            "الفقہ الاسلامی",
            "عبدہ المذنب محمد نوید چشتی عفی عنہ",
            "ابو حفص مولانا محمد عرفان",
            "عطاری",
            "مدنی",
            "Answered By :",
            "Verified by:",
            "نوٹ",
            "Written",
            "Translated",
            "Attari",
            "Madani",
            "www",
            "https",
            "Answered By:",
            "Date:",
            "مؤلف",
            "Islamic Economics Centre Darulifta Ahlesunnat (Dawat e islami)",
            "مرکز الاقتصا د الاسلامی دار الافتاء اہلسنت (دعوت اسلامی)"
        ]

        fatwa_endings = [
            "وَاللہُ اَعْلَمُ  عَزَّوَجَلَّ  وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
            "وَاللہُ اَعْلَمُ   عَزَّوَجَلَّ   وَ رَسُوْلُہٗ اَعْلَم   صَلَّی اللّٰہُ عَلَیْہِ واٰلِہٖ وَسَلَّم",
            "وَاللہُ اَعْلَمُ عزّوجل وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
            "وَاللہُ اَعْلَمُ  عَزَّوَجَلّ  وَ رَسُوْلُہٗ اَعْلَم   صلَّی اللہ علیہ واٰلہٖ وسلَّم",
            "وَاللہُ اَعْلَمُ عَزَّوَجَلّ وَ رَسُوْلُہٗ اَعْلَم صلَّی اللہ علیہ واٰلہٖ وسلَّم",
            "واللہ اعلم عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
            "واللہ اعلم  عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
            "اٰمِیْن بِجَاہِ النَّبِیِّ الْاَمِیْن صلَّی اللہ تعالٰی علیہ واٰلہٖ وسلَّم",
            "و اللہ اعلم عزوجل ورسولہ اعلم   صلی اللہ تعالیٰ علیہ وآلہ وسلم"
        ]

        if chunk in fatwa_endings:
            return True

        if any(pat in chunk for pat in garbage_patterns):
            return True

        if ("کتبہ" in chunk and len(chunk) <= 10) or ("ھ/" in chunk and len(chunk) <= 100):
            return True

        if any(keyword in chunk for keyword in [
            "الفقہ الاسلامی", "عبدہ المذنب", "Attari", "Madani", "نوٹ",
            "Answered By", "Verified by", "Date:", "مؤلف", "https", "www"
        ]) and len(chunk) <= 50:
            return True

        if any(keyword in chunk for keyword in [
            "style=", "lang=", "font-size", "font-family", "color", "background-color",
            "text-align", "margin", "padding", "border", "width", "height", "&", "#", "break-word'>"
        ]):
            return True

        return False

    # Step 4: Build chunks with garbage tag and skip garbage
    final_chunks = []
    for chunk in cleaned_chunks:
        if isinstance(chunk, dict):
            continue  # skip bracketed garbage dicts
        if not is_garbage(chunk):
            final_chunks.append({
                'text': chunk,
                'is_garbage': False
            })

    return Response({
        'chunks': final_chunks,
        'input_text': input_text
    }, status=status.HTTP_200_OK)



@api_view(["POST"])
def index_fatwa_api(request):
    """
    API to manage indexing and deletion of fatwas in Pinecone vector store.
    """
    try:
        logging.info("------------------ Fatwa indexing API called ------------------")
        
        # Extract data from request
        data = request.data
        logging.info(f"Request data received: {data}")

        chunks = data.get("chunks", [])  # Expecting a list of chunks (each as a dict)
        to_be_deleted = data.get("to_be_deleted", {})
        ids_to_delete = []
        
        if not chunks and not to_be_deleted:
            logging.warning("No chunks or deletion request found in request.")
            return Response({"success": False, "message": "Chunks list or deletion request is required."},
                            status=status.HTTP_400_BAD_REQUEST)
        
        if to_be_deleted:
            ids_to_delete = to_be_deleted.get("ids", [])
        
        logging.info(f"Chunks to be deleted: {ids_to_delete}")

        logging.info("Initializing Pinecone vector store and OpenAI embeddings...")
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large", api_key=config.OPENAI_API_KEY
        )
        pc = Pinecone(api_key=config.PINECONE_API_KEY)
        index = pc.Index("fatwa-3072-v4-test")
        vector_store = PineconeVectorStore(index=index, embedding=embeddings)
        logging.info("Pinecone and embeddings initialized successfully.")
        
        logging.info(f"Chunk data: {chunks}")
        
        results = []
        
        if ids_to_delete:
            for i, id in enumerate(ids_to_delete):
                logging.info(f"Processing deletion request for chunk {i + 1}/{len(ids_to_delete)}...")

                if not id:
                    logging.error("Deletion failed: Missing ID in chunk.")
                    return Response({"success": False, "message": "ID is required for deletion."},
                                    status=status.HTTP_400_BAD_REQUEST)

                vector_store.delete(ids=[str(id)])
                logging.info(f"Fatwa deleted successfully. ID: {id}")
                results.append({"id": id, "action": "deleted"})
        else:
            logging.info("No deletion requested. Proceeding with indexing...")

        if chunks:
            for i, chunk_data in enumerate(chunks):
                logging.info(f"Processing chunk for indexing {i + 1}/{len(chunks)}...")

                # else:
                chunk_text = chunk_data.get("chunk")
                id = chunk_data.get("id")

                if not chunk_text:
                    logging.warning(f"No chunk text found for ID: {id}. Skipping indexing.")
                    continue
                
                if int(chunk_data.get("is_indexed")) == 1:
                    logging.info(f"Chunk with ID: {id} is already indexed. Skipping.")
                    continue

                logging.debug(f"Preprocessing chunk text for ID: {id}")
                chunk_text = preprocess(chunk_text)
                
                # validate metadata not null or empty or none
                if not chunk_data.get("fatwa_id") or not chunk_data.get("title") or not chunk_data.get("pdf_url"):
                    logging.error(f"Missing metadata for chunk with ID: {id}.")
                    return Response({"success": False, "message": "Metadata fields are required."},
                                    status=status.HTTP_400_BAD_REQUEST)

                metadata = {
                    "id": id,
                    "fatwa_id": chunk_data.get("fatwa_id"),
                    "title": chunk_data.get("title"),
                    "pdf_url": chunk_data.get("pdf_url")
                }
                document = Document(page_content=chunk_text, metadata=metadata)

                logging.info(f"Indexing fatwa with ID: {id}")
                vector_store.add_documents(documents=[document], ids=[str(id)])
                logging.info(f"Fatwa indexed successfully. ID: {id}")
                results.append({"id": id, "action": "indexed"})
        else:
            logging.warning("No chunks found for indexing.")

        logging.info("All chunks processed successfully.")
        return Response({"success": True, "results": results}, status=status.HTTP_200_OK)

    except Exception as e:
        logging.exception("Error occurred while processing the fatwa indexing API.")
        return Response({"success": False, "message": str(e)},
                        status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# @csrf_exempt
# def view_search_pine(request):
#     results = []
#     final_results = []
#     original_results = []
#     reranked_results = []
#     query = ""

#     if request.method == "POST":
#         query = request.POST.get('query', '')

#         if query:
#             logging.info("---------- NEW SEARCH REQUEST ----------")
#             logging.info(f"🔍 Starting search for query: '{query}'")
                        
#             logging.info("---------------------------------------------------------------------------")

#             # === Step 2: Similarity Search ===
#             raw_results = vector_store.similarity_search_with_relevance_scores(query, k=50)
            
#             # logging.info(f"🔎 Vector search completed. {len(raw_results_01)} raw results retrieved.")
#             # logging.info(f"Raw results Type: {type(raw_results_01)}")
#             # logging.info(f"Raw results: {raw_results_01}")
            
#             logging.info("---------------------------------------------------------------------------")
            
#             # prompt = filter_results_openai_prompt(raw_results_01, query)
            
#             # raw_results = filter_results_openai(prompt)
            
#             # logging.info(f"Filtered results: {raw_results}")
            
#             logging.info("---------------------------------------------------------------------------")
            
#             if not raw_results:
#                 return JsonResponse({
#                     'query': query,
#                     'original_results': [],
#                     'reranked_results': []
#                 }, status=200)

#             documents_with_metadata = [
#                 {
#                     'text': doc.page_content,
#                     'metadata': doc.metadata,
#                     'original_score': score
#                 }
#                 for doc, score in raw_results
#             ]
            
#             logging.info(f"Documents with metadata: {documents_with_metadata}")
#             logging.info(f"Documents with metadata Type: {type(documents_with_metadata)}")
            
#             logging.info("---------------------------------------------------------------------------")
            
#             prompt = filter_fatwa_results_openai_prompt(documents_with_metadata, query)
            
#             logging.info(f"Prompt: {prompt}")
            
#             logging.info("---------------------------------------------------------------------------")
            
#             filtered_ids = filter(prompt)
            
#             logging.info(f"Filtered IDS - {filtered_ids}")
            
#             if len(filtered_ids) == 0:
#                 return render(request, 'search-pine.html', {'results': [], 'reranked_results': [], 'query': query})
            
#             logging.info("---------------------------------------------------------------------------")
            
#             documents_with_metadata = [
#                 documents_with_metadata[i] for i in filtered_ids if 0 <= i < len(documents_with_metadata)
#             ]
            
#             logging.info(f"Documents with metadata: {documents_with_metadata}")
#             logging.info(f"Documents with metadata Type: {type(documents_with_metadata)}")

#             logging.info("---------------------------------------------------------------------------")

#             # # === Step 3: Re-Ranking ===
#             model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
#             tokenizer = AutoTokenizer.from_pretrained(model_name)
#             model = AutoModelForSequenceClassification.from_pretrained(model_name)

#             inputs = tokenizer(
#                 [(query, d['text']) for d in documents_with_metadata],
#                 padding=True,
#                 truncation=True,
#                 return_tensors="pt"
#             )

#             with torch.no_grad():
#                 logits = model(**inputs).logits
#                 rerank_scores = logits.squeeze(-1).tolist()

#             for i, score in enumerate(rerank_scores):
#                 documents_with_metadata[i]['score'] = score

#             reranked = sorted(documents_with_metadata, key=lambda x: x['score'], reverse=True)
#             reranked = [r for r in reranked if r['score'] > 5]

#             # # === Step 4: Normalize Scores ===
#             reranked_results = []
#             if reranked:
#                 scores_only = [r['score'] for r in reranked]
#                 min_score, max_score = min(scores_only), max(scores_only)

#                 if max_score == min_score:
#                     percentages = [100] * len(scores_only)
#                 else:
#                     percentages = [
#                         int(((s - min_score) / (max_score - min_score)) * 100)
#                         for s in scores_only
#                     ]

#                 for i, r in enumerate(reranked):
#                     reranked_results.append({
#                         'text': r['text'],
#                         'score': round(r['score'], 4),
#                         'percentage': percentages[i],
#                         'id': int(r['metadata'].get('fatwa_id', 0)),
#                         'title': r['metadata'].get('title', ''),
#                         'pdf_url': r['metadata'].get('pdf_url', '')
#                     })

#             # # === Step 5: Prepare original raw result (optional but included) ===
#             original_results = [
#                 {
#                     'text': r['text'],
#                     'original_score': r['original_score'],
#                     'id': int(r['metadata'].get('fatwa_id', 0)),
#                     'title': r['metadata'].get('title', ''),
#                     'pdf_url': r['metadata'].get('pdf_url', '')
#                 }
#                 for r in documents_with_metadata
#             ]
            
#             logging.info(f"Original results: {original_results}")
#             logging.info(f"Reranked results: {reranked_results}")
            
#     return render(request, 'search-pine.html', {
#         'results': original_results, 'reranked_results': reranked_results, 'query': query
#     })
        

# @api_view(['POST'])
# def pinecone_search_api(request):
#     """
#     Pinecone Fatwa Search API
#     -------------------------
#     This API endpoint allows users to search the Fatwa index using Pinecone vector search and OpenAI embeddings.
#     It includes re-ranking using a cross-encoder model and supports pagination.

#     Parameters:
#     -----------
#     - query (str): The search string to process and find relevant documents.
#     - page (int): Optional. The page number for pagination (default: 1).

#     Returns:
#     --------
#     - 200 OK: Success, with search results, query, current page, and a next-page flag.
#     - 400 Bad Request: If the query parameter is missing.
#     - 500 Internal Server Error: If an unexpected error occurs during processing.
#     """
#     query = request.data.get('query', None)
#     page = int(request.data.get('page', 1))
#     results = []
#     overall_score_threshold = 80  # Threshold to filter out low-score results
#     can_next_page = False

#     logging.info("---------- NEW SEARCH REQUEST ----------")

#     if not query:
#         logging.warning("❌ Missing required parameter: 'query'")
#         return Response({'error': 'Query parameter is required.'}, status=400)

#     try:
#         logging.info(f"🔍 Starting search for query: '{query}' | Page: {page}")

#         # === Step 1: Setup Pinecone & OpenAI Embeddings ===
#         embeddings = OpenAIEmbeddings(
#             model="text-embedding-3-large",
#             api_key=config.OPENAI_API_KEY
#         )
#         index_name = "fatwa-3072-v3"
#         pc = Pinecone(api_key=config.PINECONE_API_KEY)
#         index = pc.Index(index_name)
#         vector_store = PineconeVectorStore(index=index, embedding=embeddings)
#         logging.info("✅ Pinecone and embedding setup completed.")

#         # === Step 2: Perform similarity search ===
#         raw_results = vector_store.similarity_search_with_relevance_scores(query, k=50)
#         logging.info(f"🔎 Vector search completed. {len(raw_results)} raw results retrieved.")

#         if not raw_results:
#             logging.warning("⚠️ No results retrieved from Pinecone search.")
#             return Response({
#                 'results': [],
#                 'query': query,
#                 'current_page': page,
#                 'can_next_page': False,
#             }, status=200)

#         # === Step 3: Re-Rank using cross-encoder model ===
#         logging.info("🔁 Re-ranking using Cross-Encoder...")
#         model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
#         tokenizer = AutoTokenizer.from_pretrained(model_name)
#         model = AutoModelForSequenceClassification.from_pretrained(model_name)

#         documents = [doc.page_content for doc, _ in raw_results]

#         # Prepare input pairs (query, document) for re-ranking
#         inputs = tokenizer(
#             [(query, doc) for doc in documents],
#             padding=True,
#             truncation=True,
#             return_tensors="pt"
#         )

#         with torch.no_grad():
#             logits = model(**inputs).logits
#             scores = logits.squeeze(-1)

#         # Pair documents with their re-ranked scores and sort descending
#         reranked_results = sorted(
#             zip(documents, scores.tolist()),
#             key=lambda x: x[1],
#             reverse=True
#         )

#         # === Step 4: Filter out low-score results ===
#         scores_only = [score for _, score in reranked_results]
#         if not scores_only or max(scores_only) < 5:
#             logging.warning("⚠️ All results below score threshold (5). Returning empty.")
#             results = []
#         else:
#             # Keep only results with score > 5
#             reranked_results = [(doc, score) for doc, score in reranked_results if score > 5]
#             scores_only = [score for _, score in reranked_results]

#             # === Step 5: Normalize scores to percentage ===
#             min_score = min(scores_only)
#             max_score = max(scores_only)

#             if max_score == min_score:
#                 percentages = [100] * len(scores_only)
#             else:
#                 percentages = [
#                     int(((score - min_score) / (max_score - min_score)) * 100)
#                     for score in scores_only
#                 ]

#             # Attach metadata and scores
#             results_with_percentage = [
#                 {
#                     'text': reranked_results[i][0],
#                     'score': round(reranked_results[i][1], 4),
#                     'percentage': percentages[i],
#                     'id': int(raw_results[i][0].metadata.get('fatwa_id', None)),
#                     'title': raw_results[i][0].metadata.get('title', None),
#                     'pdf_url': raw_results[i][0].metadata.get('pdf_url', None),
#                 }
#                 for i in range(len(reranked_results))
#             ]

#             logging.info(f"🎯 Highest score percentage: {max(percentages)}")

#             # === Step 6: Apply pagination and filtering ===
#             if max(percentages) > overall_score_threshold:
#                 filtered_results = [
#                     r for r in results_with_percentage if r['percentage'] > overall_score_threshold
#                 ]
#                 start = (page - 1) * 10
#                 page_results = filtered_results[start:start + 11]
#                 can_next_page = len(page_results) >= 11
#                 results = page_results[:10]
#                 logging.info(f"📄 Returning paginated results: Page {page} | Next: {can_next_page}")
#             else:
#                 results = results_with_percentage[:2]
#                 can_next_page = False
#                 logging.info("🔝 Max score under threshold; returning top 2 results only.")

#     except Exception as e:
#         logging.error(f"❗ Internal error occurred: {str(e)}", exc_info=True)
#         return Response({'error': 'An internal server error occurred. Please try again later.'}, status=500)

#     # === Step 7: Final Response ===
#     return Response({
#         'results': results,
#         'query': query,
#         'current_page': page,
#         'can_next_page': can_next_page,
#     }, status=200)
 
# @api_view(['POST'])
# def pinecone_search_api_v0(request):
#     """
#     Pinecone Fatwa Search API
#     -------------------------
#     This API endpoint allows users to search the Fatwa index using Pinecone vector search and OpenAI embeddings.
#     It supports paginated responses and filters search results based on a predefined score threshold.

#     Parameters:
#     -----------
#     - query (str): The search query to process and find relevant results.
#     - page (int): The page number for paginated results (default is 1).

#     Returns:
#     --------
#     - 200 OK: A successful response containing the search results, query, current page, and a flag indicating if there is a next page.
#     - 400 Bad Request: If the query parameter is missing.
#     - 500 Internal Server Error: If an unexpected error occurs during the search process.
#     """
#     query = request.data.get('query', None)
#     page = int(request.data.get('page', 1))
#     results = []
#     overall_score_threshold = 0.80  # Adjust based on how strict you want to filter
#     can_next_page = False

#     logging.info("----------------------------------------------------------------")

#     if not query:
#         logging.warning("Query parameter is missing.")
#         return Response({'error': 'Query parameter is required.'}, status=400)

#     try:
#         logging.info(f"Processing query: {query}, Page: {page}")

#         # Setup Pinecone & OpenAI Embeddings
#         embeddings = OpenAIEmbeddings(
#             model="text-embedding-3-large",
#             api_key=config.OPENAI_API_KEY
#         )
#         index_name = "fatwa-3072-v3"
#         pc = Pinecone(api_key=config.PINECONE_API_KEY)
#         index = pc.Index(index_name)
#         vector_store = PineconeVectorStore(index=index, embedding=embeddings)

#         # Run similarity search
#         raw_results = vector_store.similarity_search_with_relevance_scores(query, k=50)
#         logging.info(f"Search completed. Retrieved {len(raw_results)} results.")

#         # Calculate max score
#         max_score = max(score for _, score in raw_results) if raw_results else 0
#         max_score = round(max_score, 2)
#         logging.info(f"Max score: {max_score}")

#         # Apply filtering
#         if max_score > overall_score_threshold:
#             filtered_results = [
#                 {'text': doc.page_content, 'score': round(score, 4), 'id': int(doc.metadata.get('fatwa_id', None)), 'title': doc.metadata.get('title', None), 'pdf_url': doc.metadata.get('pdf_url', None)}
#                 for doc, score in raw_results if score > overall_score_threshold
#             ]

#             start = (page - 1) * 10
#             page_results = filtered_results[start:start + 11]
#             can_next_page = len(page_results) >= 11
#             results = page_results[:10]

#             logging.info(f"Filtered results count: {len(results)}, Can next page: {can_next_page}")
#         else:
#             logging.info("Max score below threshold, applying alternative filtering.")
#             if page == 1:
#                 two_percent_threshold = max_score * 0.90
#                 results = [
#                     {'text': doc.page_content, 'score': round(score, 4), 'id': int(doc.metadata.get('fatwa_id', None)), 'title': doc.metadata.get('title', None), 'pdf_url': doc.metadata.get('pdf_url', None)}
#                     for doc, score in raw_results if score >= two_percent_threshold
#                 ][:5]
#             can_next_page = False

#     except Exception as e:
#         logging.error(f"Error during Pinecone search process: {str(e)}", exc_info=True)
#         return Response({'error': 'An internal server error occurred. Please try again later.'}, status=500)

#     return Response({
#         'results': results,
#         'query': query,
#         'current_page': page,
#         'can_next_page': can_next_page,
#     }, status=200)



# def view_search(request):
#     query = request.GET.get('query', None)
#     page = int(request.GET.get('page', 1))  # Default to page 1 if not provided
#     results = []
#     total_pages = 1
#     overall_score_threshold = 20

#     if query:
#         try:
#             processed_query = preprocess(query)  # Preprocess the query
#             # Generate vector representation
#             vectors = generate_vectors_openai(processed_query)

#             index = "fatwa_search_3072"
#             # Calculate the starting point for pagination
#             start = (page - 1) * 10
#             raw_results = search_elastic_fatwa_search(
#                 vectors, index, start=start)

#             # Check if any score is above 50%
#             if any(result["score"] > overall_score_threshold for result in raw_results):
#                 # Filter results with scores above 50%
#                 filtered_results = [
#                     result for result in raw_results if result["score"] > overall_score_threshold]

#                 # Pagination logic: Determine total pages
#                 # Round up for partial pages
#                 total_pages = (len(filtered_results) + 9) // 10
#                 # Paginate the filtered results
#                 results = filtered_results[start:start + 10]
#             else:
#                 # Display top 2% data with a maximum of 5 results
#                 max_score = max(result["score"] for result in raw_results)
#                 two_percent_threshold = max_score * 0.98
#                 results = [res for res in raw_results if res["score"]
#                            >= two_percent_threshold][:5]

#         except Exception as e:
#             logging.error(f"Error in search: {str(e)}")
#             return JsonResponse({'error': f"An error occurred: {str(e)}"}, status=500)

#     return render(request, 'search.html', {
#         'results': results,
#         'query': query,
#         'current_page': page,
#         'total_pages': total_pages,
#         'page_range': range(1, total_pages + 1)
#     })


# @api_view(['POST'])
# def fatwa_search_api(request):
#     """
#     Fatwa Search API
#     ----------------
#     This API endpoint allows users to search the Fatwa index using a query string. It supports paginated responses 
#     and filters search results based on a predefined score threshold.

#     Parameters:
#     -----------
#     - query (str): The search query to process and find relevant results.
#     - page (int): The page number for paginated results (default is 1).

#     Returns:
#     --------
#     - 200 OK: A successful response containing the search results, query, current page, and a flag indicating if there is a next page.
#     - 400 Bad Request: If the query parameter is missing.
#     - 500 Internal Server Error: If an unexpected error occurs during the search process.
#     """
#     query = request.data.get('query', None)
#     page = int(request.data.get('page', 1))
#     results = []
#     overall_score_threshold = 1.30
#     can_next_page = False

#     logging.info(
#         "----------------------------------------------------------------")

#     if not query:
#         logging.warning("Query parameter is missing.")
#         return Response({'error': 'Query parameter is required.'}, status=400)

#     try:
#         logging.info(f"Processing query: {query}, Page: {page}")

#         # Preprocess the query
#         processed_query = preprocess(query)
#         logging.info("Query successfully preprocessed.")

#         # Generate vectors using OpenAI API
#         vectors = generate_vectors_openai(processed_query)
#         logging.info("Vectors generated successfully.")

#         # Search in Elasticsearch
#         index = "fatwa_search_3072"
#         start = (page - 1) * 10
#         raw_results = search_elastic_fatwa_search(vectors, index, start=start)
#         logging.info(
#             f"Search completed. Retrieved {len(raw_results)} results.")

#         # Calculate maximum score
#         max_score = max(result["score"]
#                         for result in raw_results) if raw_results else 0
#         max_score = round(max_score, 2)
#         logging.info(f"Max score: {max_score}")

#         # Filter results based on the score threshold
#         if max_score > overall_score_threshold:
#             filtered_results = [
#                 result for result in raw_results if result["score"] > overall_score_threshold]
#             results = filtered_results[start:start + 11]
#             can_next_page = len(results) >= 11
#             results = results[:10]  # Limit to 10 results per page
#             logging.info(
#                 f"Filtered results count: {len(results)}, Can next page: {can_next_page}")

#         else:
#             logging.info(
#                 "Max score below threshold, applying alternative filtering.")
#             if page == 1:
#                 two_percent_threshold = max_score * 0.98
#                 results = [res for res in raw_results if res["score"]
#                            >= two_percent_threshold][:5]
#             can_next_page = False

#     except Exception as e:
#         logging.error(f"Error during search process: {str(e)}", exc_info=True)
#         return Response({'error': 'An internal server error occurred. Please try again later.'}, status=500)

#     return Response({
#         'results': results,
#         'query': query,
#         'current_page': page,
#         'can_next_page': can_next_page,
#     }, status=200)


# def create_fatwa_chunks(request):
#     input_text = ""
#     chunks = []

#     if request.method == "POST":
#         input_text = request.POST.get("text_input", "")

#         # Step 1: Raw splitting
#         delimiter = "\n"
#         raw_chunks = [chunk.strip() for chunk in input_text.split(delimiter) if chunk.strip()]

#         # Step 2: Garbage marking based on patterns
#         def is_garbage(chunk: str) -> bool:
#             chunk = chunk.strip()

#             garbage_patterns = [
#                 "<",  # HTML tags
#                 "الصَّوَابِ",
#                 "ِ اَللّٰھُمَّ ھِدَایَۃَ الْحَقِّ وَالصَّوَابِ",
#                 "عصبہ",
#                 "ــــ",  # Elongated dashes
#                 "وَاللہُ اَعْلَمُ عَزَّوَجَلَّ",
#                 "الفقہ الاسلامی",
#                 "عبدہ المذنب محمد نوید چشتی عفی عنہ",
#                 "ابو حفص مولانا محمد عرفان",
#                 "عطاری",
#                 "مدنی",
#                 "Answered By :",
#                 "Verified by:",
#                 "نوٹ",
#                 "Written",
#                 "Translated",
#                 "Attari",
#                 "Madani",
#                 "www",
#                 "https",
#                 "Answered By:",
#                 "Date:",
#                 "مؤلف",
#                 "Islamic Economics Centre Darulifta Ahlesunnat (Dawat e islami)",
#                 "مرکز الاقتصا د الاسلامی دار الافتاء اہلسنت (دعوت اسلامی)"
#             ]

#             # Final fatwa ending statements
#             fatwa_endings = [
#                 "وَاللہُ اَعْلَمُ  عَزَّوَجَلَّ  وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
#                 "وَاللہُ اَعْلَمُ   عَزَّوَجَلَّ   وَ رَسُوْلُہٗ اَعْلَم   صَلَّی اللّٰہُ عَلَیْہِ واٰلِہٖ وَسَلَّم",
#                 "وَاللہُ اَعْلَمُ عزّوجل وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
#                 "وَاللہُ اَعْلَمُ  عَزَّوَجَلّ  وَ رَسُوْلُہٗ اَعْلَم   صلَّی اللہ علیہ واٰلہٖ وسلَّم",
#                 "وَاللہُ اَعْلَمُ عَزَّوَجَلّ وَ رَسُوْلُہٗ اَعْلَم صلَّی اللہ علیہ واٰلہٖ وسلَّم",
#                 "واللہ اعلم عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
#                 "واللہ اعلم  عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
#                 "اٰمِیْن بِجَاہِ النَّبِیِّ الْاَمِیْن صلَّی اللہ تعالٰی علیہ واٰلہٖ وسلَّم"
#             ]

#             if chunk in fatwa_endings:
#                 return True

#             if any(pat in chunk for pat in garbage_patterns):
#                 return True

#             if ("کتبہ" in chunk and len(chunk) <= 10) or ("ھ/" in chunk and len(chunk) <= 100):
#                 return True

#             if any(keyword in chunk for keyword in [
#                 "الفقہ الاسلامی", "عبدہ المذنب", "Attari", "Madani", "نوٹ",
#                 "Answered By", "Verified by", "Date:", "مؤلف", "https", "www"
#             ]) and len(chunk) <= 50:
#                 return True
            
#             if any(keyword in chunk for keyword in [
#                 "style=", "lang=", "font-size", "font-family", "color", "background-color",
#                 "text-align", "margin", "padding", "border", "width", "height", "&", "#", "break-word'>"
#             ]):
#                 return True

#             return False

#         # Step 3: Tag chunks
#         chunks = [{'text': chunk, 'is_garbage': is_garbage(chunk)} for chunk in raw_chunks]

#     return render(request, 'chunk-fatwa.html', {
#         'chunks': chunks,
#         'input_text': input_text
#     })
           
        
# Condition 2: Reindex fatwa
        # elif not is_indexed and to_be_deleted:
        #     if not all([id, fatwa_id, chunk, title, pdf_url]):
        #         logging.warning("Missing fields for reindexing.")
        #         return Response({"success": False, "message": "All fields are required"},
        #                         status=status.HTTP_400_BAD_REQUEST)

        #     vector_store.delete(ids=[str(id)])
        #     logging.info(f"Fatwa deleted for reindexing. ID: {id}")

        #     chunk_text = preprocess(chunk)
        #     metadata = {"id": id, "fatwa_id": fatwa_id, "title": title, "pdf_url": pdf_url}
        #     document = Document(page_content=chunk_text, metadata=metadata)

        #     vector_store.add_documents(documents=[document], ids=[str(id)])
        #     logging.info(f"Fatwa reindexed successfully. ID: {id}")
        #     return Response({"success": True, "status": 2, "message": "Fatwa reindexed successfully."},
        #                     status=status.HTTP_200_OK)

        # Condition 3: Delete fatwa
        # elif is_indexed and to_be_deleted:
        #     if not id:
        #         logging.warning("ID missing for deletion.")
        #         return Response({"success": False, "message": "ID is required for deletion"},
        #                         status=status.HTTP_400_BAD_REQUEST)

        #     vector_store.delete(ids=[str(id)])
        #     logging.info(f"Fatwa deleted successfully. ID: {id}")
        #     return Response({"success": True, "status": 3, "message": "Fatwa deleted successfully."},
        #                     status=status.HTTP_200_OK)

        # else:
        #     logging.error("Invalid condition or incomplete data.")
        #     return Response({"success": False, "message": "Invalid request."},
        #                     status=status.HTTP_400_BAD_REQUEST)



# Database connection details
# DB_HOST = config.DB_HOST
# DB_USER = config.DB_USER
# DB_PASSWORD = config.DB_PASSWORD
# DB_NAME = config.DB_NAME

# conn = pymysql.connect(host=DB_HOST, user=DB_USER, password=DB_PASSWORD, database=DB_NAME, charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)

# def fatwa_chunks_list(request):
#     try:
#         # Establish database connection
#         conn = pymysql.connect(host=DB_HOST, user=DB_USER, password=DB_PASSWORD, database=DB_NAME, charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)
#         cursor = conn.cursor()

#         # Get unique fatwa_ids
#         cursor.execute("SELECT DISTINCT fatwa_id FROM fatwa_chunks")
#         fatwa_ids = [row["fatwa_id"] for row in cursor.fetchall()]

#         if not fatwa_ids:
#             return JsonResponse({"success": False, "message": "No fatwa chunks found."}, status=404)

#         # Pagination setup
#         paginator = Paginator(fatwa_ids, 1)  # Show one fatwa_id per page
#         page_number = int(request.GET.get("page", 1))
#         current_fatwa_id = paginator.get_page(page_number).object_list[0]

#         # Fetch chunks for the current fatwa_id
#         cursor.execute("SELECT id, fatwa_id, chunk, is_indexed, to_be_deleted FROM fatwa_chunks WHERE fatwa_id = %s", (current_fatwa_id,))
#         fatwa_chunks = cursor.fetchall()  # Fetch as a list of dictionaries

#         return render(request, "fatwa_chunks.html", {
#             "fatwa_chunks": fatwa_chunks,  # Now properly formatted for Django template
#             "page_obj": paginator.get_page(page_number),
#         })

#     except pymysql.MySQLError as e:
#         return JsonResponse({"success": False, "message": f"MySQL Error: {str(e)}"}, status=500)
#     except Exception as e:
#         return JsonResponse({"success": False, "message": f"Unexpected Error: {str(e)}"}, status=500)
#     finally:
#         if cursor:
#             cursor.close()
#         if conn:
#             conn.close()


# def fatwa_chunks_list(request):
#     try:
#         conn = pymysql.connect(host=DB_HOST, user=DB_USER, password=DB_PASSWORD, database=DB_NAME, charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)
#         cursor = conn.cursor()

#         search_fatwa_id = request.GET.get("search_fatwa_id", "").strip()

#         if search_fatwa_id:
#             # Fetch chunks for the entered fatwa_id
#             cursor.execute("SELECT id, fatwa_id, chunk, is_indexed, to_be_deleted FROM fatwa_chunks WHERE fatwa_id = %s", (search_fatwa_id,))
#             fatwa_chunks = cursor.fetchall()
#         else:
#             # Get unique fatwa_ids for pagination
#             cursor.execute("SELECT DISTINCT fatwa_id FROM fatwa_chunks")
#             fatwa_ids = [row["fatwa_id"] for row in cursor.fetchall()]

#             if not fatwa_ids:
#                 return JsonResponse({"success": False, "message": "No fatwa chunks found."}, status=404)

#             paginator = Paginator(fatwa_ids, 1)  # One fatwa_id per page
#             page_number = int(request.GET.get("page", 1))
#             current_fatwa_id = paginator.get_page(page_number).object_list[0]

#             # Fetch chunks for the current fatwa_id
#             cursor.execute("SELECT id, fatwa_id, chunk, is_indexed, to_be_deleted FROM fatwa_chunks WHERE fatwa_id = %s", (current_fatwa_id,))
#             fatwa_chunks = cursor.fetchall()

#         return render(request, "fatwa_chunks.html", {
#             "fatwa_chunks": fatwa_chunks,
#             "page_obj": paginator.get_page(page_number) if not search_fatwa_id else None,
#             "search_fatwa_id": search_fatwa_id,
#         })

#     except pymysql.MySQLError as e:
#         return JsonResponse({"success": False, "message": f"MySQL Error: {str(e)}"}, status=500)
#     except Exception as e:
#         return JsonResponse({"success": False, "message": f"Unexpected Error: {str(e)}"}, status=500)
#     finally:
#         if cursor:
#             cursor.close()
#         if conn:
#             conn.close()



# @csrf_exempt
# def delete_chunk(request):
#     if request.method != "POST":
#         return JsonResponse({"success": False, "message": "Invalid request method"}, status=405)

#     try:
#         data = json.loads(request.body)
#         chunk_id = data.get("chunk_id")

#         if not chunk_id:
#             return JsonResponse({"success": False, "message": "Chunk ID is required"}, status=400)

#         # Database Connection
#         conn = pymysql.connect(host=DB_HOST, user=DB_USER, password=DB_PASSWORD, database=DB_NAME, charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)
#         cursor = conn.cursor()

#         # Update the chunk's `to_be_deleted` flag
#         query = "UPDATE fatwa_chunks SET to_be_deleted = 1 WHERE id = %s"
#         cursor.execute(query, (chunk_id,))
#         conn.commit()

#         if cursor.rowcount == 0:
#             return JsonResponse({"success": False, "message": "Chunk not found"}, status=404)

#         return JsonResponse({"success": True, "message": "Chunk flagged as deleted"})

#     except pymysql.MySQLError as e:
#         return JsonResponse({"success": False, "message": f"MySQL error: {str(e)}"}, status=500)
    
#     except Exception as e:
#         return JsonResponse({"success": False, "message": f"Error: {str(e)}"}, status=500)

#     finally:
#         if 'conn' in locals() and conn:
#             conn.close()



# @csrf_exempt
# def toggle_indexed(request):
#     if request.method != "POST":
#         return JsonResponse({"success": False, "message": "Invalid request method"}, status=405)

#     try:
#         data = json.loads(request.body)
#         chunk_id = data.get("chunk_id")

#         if not chunk_id:
#             return JsonResponse({"success": False, "message": "Chunk ID is required"}, status=400)

#         # Database Connection
#         conn = pymysql.connect(host=DB_HOST, user=DB_USER, password=DB_PASSWORD, database=DB_NAME, charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)
#         cursor = conn.cursor()

#         # Toggle the chunk's `is_indexed` flag
#         query = "UPDATE fatwa_chunks SET is_indexed = NOT is_indexed WHERE id = %s"
        
#         cursor.execute(query, (chunk_id,))
#         conn.commit()

#         if cursor.rowcount == 0:
#             return JsonResponse({"success": False, "message": "Chunk not found"}, status=404)

#         return JsonResponse({"success": True, "message": "Chunk indexed status toggled"})

#     except pymysql.MySQLError as e:
#         return JsonResponse({"success": False, "message": f"MySQL error: {str(e)}"}, status=500)
    
#     except Exception as e:
#         return JsonResponse({"success": False, "message": f"Error: {str(e)}"}, status=500)

#     finally:
#         if 'conn' in locals() and conn:
#             conn.close()


# @csrf_exempt
# def merge_chunks(request):
#     if request.method == "POST":
#         try:
#             data = json.loads(request.body)
#             chunk_ids = data.get("chunk_ids", [])

#             if len(chunk_ids) < 2:
#                 return JsonResponse({"success": False, "message": "Select at least two chunks!"}, status=400)

#             # Establish database connection
#             conn = pymysql.connect(host=DB_HOST, user=DB_USER, password=DB_PASSWORD, database=DB_NAME, charset="utf8mb4")
#             cursor = conn.cursor()

#             # Fetch chunks from the database
#             format_strings = ",".join(["%s"] * len(chunk_ids))  # Dynamic query for IN clause
#             cursor.execute(f"SELECT id, chunk FROM fatwa_chunks WHERE id IN ({format_strings})", tuple(chunk_ids))
#             chunks = cursor.fetchall()

#             if not chunks or len(chunks) < 2:
#                 return JsonResponse({"success": False, "message": "Chunks not found!"}, status=400)

#             # Define the main chunk (first selected one)
#             main_chunk_id = chunks[0][0]  # First chunk ID
#             main_chunk_text = chunks[0][1]  # First chunk content
#             other_chunks = chunks[1:]  # Remaining chunks

#             # Update all other chunks with the merged content
#             for chunk in other_chunks:
#                 updated_chunk_text = main_chunk_text + " " + chunk[1]
#                 cursor.execute("UPDATE fatwa_chunks SET chunk = %s, is_indexed = False WHERE id = %s", (updated_chunk_text, chunk[0]))
#                 cursor.execute("UPDATE fatwa_chunks SET to_be_deleted = True WHERE id = %s", (chunk[0],))

#             # Mark the main chunk to be deleted
#             cursor.execute("UPDATE fatwa_chunks SET to_be_deleted = True WHERE id = %s", (main_chunk_id,))

#             # Commit changes
#             conn.commit()

#             return JsonResponse({"success": True})

#         except pymysql.MySQLError as e:
#             return JsonResponse({"success": False, "message": f"MySQL Error: {str(e)}"}, status=500)
#         except Exception as e:
#             return JsonResponse({"success": False, "message": f"Unexpected Error: {str(e)}"}, status=500)
#         finally:
#             if cursor:
#                 cursor.close()
#             if conn:
#                 conn.close()

#     return JsonResponse({"success": False, "message": "Invalid request"}, status=400)
