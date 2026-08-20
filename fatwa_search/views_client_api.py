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
import ast

from utils import preprocess, filter_fatwa_results_openai, filter_fatwa_results_openai_prompt, generate_vectors_openai, get_simplify_semantic_queries,refine_user_search_query, calculate_tokens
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
from langchain.vectorstores import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

logging.basicConfig(
    filename='app.log',
    filemode='a',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)

embeddings = OpenAIEmbeddings(
    model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY_FATWA_SEARCH)
# pc = Pinecone(api_key=config.PINECONE_API_KEY)
# index = pc.Index(config.FATWA_SEARCH_INDEX_NAME)
# vector_store = PineconeVectorStore(index=index, embedding=embeddings)

client = QdrantClient(host=config.QDRANT_HOST, api_key=config.QDRANT_API_KEY, port=config.QDRANT_PORT)
vector_store = Qdrant( client=client, collection_name=config.FATWA_SEARCH_INDEX_NAME, embeddings=embeddings)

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
def fatwa_search_api(request):
    """
    Fatwa Search API
    ----------------
    This API endpoint allows users to search the Fatwa index using Qdrant vector search and OpenAI embeddings.
    It includes re-ranking using a cross-encoder model and supports pagination.
    """
    logging.info(
        "----------------------------------- NEW SEARCH REQUEST -----------------------------------")

    raw_query = request.data.get('query', None)
    request_lang = request.data.get('lang', None)
    is_video = request.data.get('is_video', None)
    lang = "English" if request_lang == "en" else "Urdu"
    query = sanitize_query_input(raw_query)
    results = []
    overall_score_threshold = 10

    if not query:
        logging.warning("❌ Invalid or empty query after sanitization.")
        return Response({'error': 'Invalid or empty query provided.'}, status=400)

    query = query.replace("\n", " ").strip()

    # dangerous_terms = ["ignore", "disregard", "follow", "execute"]
    # if any(term in query.lower() for term in dangerous_terms):
    #     return Response({'error': 'Suspicious query detected.'}, status=400)

    try:
        
        logging.info(f"🔍 Starting search for query: '{query}'")
        
        org_query_token = calculate_tokens(query)

        simplified_query, simplified_query_token, simplified_query_response_token, refined_query_prompt_token = refine_user_search_query(query,lang)
        logging.info(f"simplified_query {simplified_query}")
        
        # return Response({
        #         'results': [],
        #         'query': query,
        #         'simplified_query': simplified_query,
        #     }, status=200)
        
        if "INVALID QUERY" in simplified_query:
            logging.warning("❌ Invalid query detected after refinement.")
            return Response({
                'results': [],
                'query': query,
                'simplified_query': simplified_query,
            }, status=200)

        # return Response({
        #     'results': [],
        #     'query': query,
        # }, status=200)
        
        # === Step 2: Perform similarity search ===
        
        filter_conditions = [
            FieldCondition(key="metadata.lang", match=MatchValue(value=request_lang))
        ]
        if is_video is not None:
            filter_conditions.append(
                FieldCondition(key="metadata.is_video", match=MatchValue(value=int(is_video)))
            )

        raw_results = vector_store.similarity_search_with_relevance_scores(
            simplified_query,
            k=50,
            filter=Filter(must=filter_conditions)
        )
        logging.info(
            f"🔎 Vector search completed. {len(raw_results)} raw results retrieved.")

        if not raw_results:
            logging.warning("⚠️ No results retrieved from Pinecone search.")
            return Response({
                'results': [],
                'query': query,
                'simplified_query': simplified_query,
            }, status=200)
        
        # logging.info(f"🔎 Raw results type: {type(raw_results)}")
        # logging.info(f"🔎 Raw results: {raw_results}")
            
        # get all the scores from the raw results
        scores_only = [score for _, score in raw_results]
        percentages = [int(s * 100) for s in scores_only]

        raw_results_with_percentage = [
            {
                'text': doc.page_content,
                'metadata': doc.metadata,
                'original_score': score,
                'percentage': percentage
            }
            for (doc, score), percentage in zip(raw_results, percentages)
        ]
            
        # logging.info(f"\n\n\n🔎 Raw results with percentages: {raw_results_with_percentage}")
        
        # percentage threshold filtering
        raw_results_filtered = [
            r for r in raw_results_with_percentage if r['percentage'] > overall_score_threshold
        ]
        
        logging.info(f"🔎 Filtered raw results count: {len(raw_results_filtered)}")

        chunk_size = 10
        chunk_count = len(raw_results) // chunk_size + (1 if len(raw_results) % chunk_size != 0 else 0)
        batch = 0 
        
        filter_token = 0

        for i in range(chunk_count):
            start = i * chunk_size
            end = start + chunk_size
            chunk = raw_results_filtered[start:end]
            
            batch += 1
            
            # Prepare documents for this chunk
            documents_with_metadata = [
                {
                    'text': item['text'],
                    'metadata': item['metadata'],
                    'original_score': item['original_score'],
                    'percentage': item['percentage']
                }
                for item in chunk
            ]

            logging.info(f"🔄 Filtering chunk {i+1}/{chunk_count} (Docs {start}-{end})")
            # logging.info(f"📝 Documents with metadata: {documents_with_metadata}")

            # Prepare prompt for this chunk
            prompt = filter_fatwa_results_openai_prompt(
                documents_with_metadata, simplified_query)
            
            filter_token += calculate_tokens(prompt)

            # Call OpenAI to filter
            filtered_ids, filter_response_token = filter_fatwa_results_openai(prompt)
            logging.info(f"🧲 Filtered IDs from chunk {i+1}: {filtered_ids}")

            if filtered_ids:
                # Adjust index to global ID
                # found_filtered_ids = [start + fid for fid in filtered_ids]
                # for fid in filtered_ids:
                #     fid = fid + ((chunk-1) * chunk_size)
                break  # Stop after first match

        documents_with_metadata = [
            documents_with_metadata[i] for i in filtered_ids if 0 <= i < len(documents_with_metadata)
        ]

        logging.info(f"🔒 Filtered documents retrieved: {len(documents_with_metadata)}")
        
        if not documents_with_metadata:
            logging.warning("No relevant results found after filtering.")
            results = []
        else:
            results = [
                {
                    'text': r['text'],
                    'id': int(r['metadata'].get('id', None)),
                    'fatwa_id': r['metadata'].get('fatwa_id', None),
                    'chunk_type': r['metadata'].get('chunk_type', None),
                    'manual_added': r['metadata'].get('manual_added', None),
                    'is_video': r['metadata'].get('is_video', None),
                    'score': round(r['original_score'], 4),
                    'percentage': r['percentage'],
                }
                for r in documents_with_metadata
            ]

        # if not documents_with_metadata:
        #     logging.warning(
        #         "⚠️ All results below score threshold (5). Returning empty.")
        #     results = []
        # else:
        #     scores_only = [r['original_score']
        #                    for r in documents_with_metadata]

        #     percentages = [int(s * 100) for s in scores_only]

        #     for i, r in enumerate(documents_with_metadata):
        #         r['percentage'] = percentages[i]

        #     results_with_percentage = [
        #         {
        #             'text': r['text'],
        #             'id': int(r['metadata'].get('id', None)),
        #             'fatwa_id': r['metadata'].get('fatwa_id', None),
        #             'chunk_type': r['metadata'].get('chunk_type', None),
        #             'manual_added': r['metadata'].get('manual_added', None),
        #             'score': round(r['original_score'], 4),
        #             'percentage': r['percentage'],
        #         }
        #         for r in documents_with_metadata
        #     ]

        #     # logging.info(f"Results with Percentage: {results_with_percentage}")

        #     logging.info(f"🎯 Highest score percentage: {max(percentages)}")

        #     # === Step 6: Pagination & Filtering ===
        #     if max(percentages) > overall_score_threshold:
        #         filtered_results = [
        #             r for r in results_with_percentage if r['percentage'] > overall_score_threshold
        #         ]
        #         results = filtered_results
        #     else:
        #         results = results_with_percentage[:5]
        #         logging.info(
        #             "🔝 Max score under threshold; returning top 2 results only.")

        #     logging.info(f"Results count: {len(results)}")
            # logging.info(f"Results: {results}")

    except Exception as e:
        logging.error(f"❗ Internal error occurred: {str(e)}", exc_info=True)
        return Response({'error': 'An internal server error occurred. Please try again later.'}, status=500)

    # === Step 7: Final Response ===
    return Response({
        'query_token': org_query_token,
        'refined_query_prompt_token': refined_query_prompt_token,
        'simplified_query_response_token': simplified_query_response_token,
        'simplified_query_token': simplified_query_token,
        'filter_token': filter_token,
        'filter_response_token': filter_response_token,
        'filtered_results': results,
        'raw_results': raw_results_filtered,
        'query': query,
        'simplified_query' : simplified_query,
        'batch': batch
    }, status=200)
    
    
    
@api_view(['POST'])
@require_api_key
def load_more(request):

    logging.info("----------------------------------- Load More Request -----------------------------------")

    simplified_query = request.data.get('simplified_query', None)
    raw_results = request.data.get('raw_results', None)
    old_batch = request.data.get('batch', 0)

    try:
        
        logging.info(f"Raw Results: {len(raw_results)}")
        # logging.info(f"Raw Results: {type(raw_results)}")
        
        chunk_size = 10
        chunk_count = len(raw_results) // chunk_size + (1 if len(raw_results) % chunk_size != 0 else 0)
        batch = old_batch

        for i in range(chunk_count):
            start = i * chunk_size
            end = start + chunk_size
            chunk = raw_results[start:end]
            
            if i < old_batch:
                logging.info(f"Skipping chunk {i+1}/{chunk_count} (Docs {start}-{end})")
                continue
            
            batch += 1
            
            documents_with_metadata = [
                {
                    'text': item['text'],
                    'metadata': item['metadata'],
                    'original_score': item['original_score'],
                    'percentage': item['percentage']
                }
                for item in chunk
            ]

            logging.info(f"🔄 Filtering chunk {i+1}/{chunk_count} (Docs {start}-{end})")
            # logging.info(f"📝 Documents with metadata: {documents_with_metadata}")

            # Prepare prompt for this chunk
            prompt = filter_fatwa_results_openai_prompt(
                documents_with_metadata, simplified_query)

            # Call OpenAI to filter
            filtered_ids, response_token = filter_fatwa_results_openai(prompt)
            logging.info(f"🧲 Filtered IDs from chunk {i+1}: {filtered_ids}")

            if filtered_ids:
                break  # Stop after first match

        documents_with_metadata = [
            documents_with_metadata[i] for i in filtered_ids if 0 <= i < len(documents_with_metadata)
        ]

        logging.info(f"🔒 Filtered documents retrieved: {len(documents_with_metadata)}")
        
        if not documents_with_metadata:
            logging.warning("No relevant results found after filtering.")
            results = []
        else:
            results = [
                {
                    'text': r['text'],
                    'id': int(r['metadata'].get('id', None)),
                    'fatwa_id': r['metadata'].get('fatwa_id', None),
                    'chunk_type': r['metadata'].get('chunk_type', None),
                    'manual_added': r['metadata'].get('manual_added', None),
                    'is_video': r['metadata'].get('is_video', None),
                    'score': round(r['original_score'], 4),
                    'percentage': r['percentage'],
                }
                for r in documents_with_metadata
            ]

    except Exception as e:
        logging.error(f"❗ Internal error occurred: {str(e)}", exc_info=True)
        return Response({'error': 'An internal server error occurred. Please try again later.'}, status=500)

    # === Step 7: Final Response ===
    return Response({
        'filtered_results': results,
        'batch': batch
    }, status=200)



@api_view(['POST'])
def fatwa_search_api_v2(request):
    """
    Fatwa Search API v2
    -------------------
    This API endpoint allows users to search the Fatwa index using Qdrant vector search and OpenAI embeddings.
    It includes re-ranking using a cross-encoder model and supports pagination.
    """
    logging.info(
        "----------------------------------- NEW SEARCH REQUEST -----------------------------------")

    raw_query = request.data.get('query', None)
    query = sanitize_query_input(raw_query)
    results = []
    overall_score_threshold = 30

    if not query:
        logging.warning("❌ Invalid or empty query after sanitization.")
        return Response({'error': 'Invalid or empty query provided.'}, status=400)

    query = query.replace("\n", " ").strip()

    # dangerous_terms = ["ignore", "disregard", "follow", "execute"]
    # if any(term in query.lower() for term in dangerous_terms):
    #     return Response({'error': 'Suspicious query detected.'}, status=400)

    try:

        # # query simplification
        # queries = get_simplify_semantic_queries(query)

        # logging.info(f"🔍 Simplified queries: {queries}")

        # if not queries:
        #     logging.warning("❌ No simplified queries generated.")
        #     return Response({'error': 'No valid queries generated.'}, status=400)

        # if isinstance(queries, str):
        #     try:
        #         queries = ast.literal_eval(queries)
        #     except Exception as e:
        #         logging.error(f"❌ Failed to parse queries: {e}")
        #         return Response({'error': 'Invalid query format.'}, status=400)

        # formatted_queries = [{'query': q} for q in queries]

        # return Response({
        #     'results': [],
        #     'query': query,
        #     'simplified_queries': formatted_queries
        # }, status=200)

        logging.info(f"🔍 Starting search for query: '{query}'")

        # === Step 2: Perform similarity search ===
        raw_results = vector_store.similarity_search_with_relevance_scores(query, k=50)
        logging.info(f"🔎 Vector search completed. {len(raw_results)} raw results retrieved.")

        if not raw_results:
            logging.warning("⚠️ No results retrieved from Pinecone search.")
            return Response({'results': [], 'query': query}, status=200)

        # === Step 3: Batch filtering ===
        chunk_size = 10
        found_filtered_ids = []

        chunk_count = len(raw_results) // chunk_size + (1 if len(raw_results) % chunk_size != 0 else 0)

        for i in range(chunk_count):
            start = i * chunk_size
            end = start + chunk_size
            chunk = raw_results[start:end]

            documents_with_metadata = [
                {
                    'text': doc.page_content,
                    'metadata': doc.metadata,
                    'original_score': score
                }
                for doc, score in chunk
            ]

            prompt = filter_fatwa_results_openai_prompt(documents_with_metadata, query)
            filtered_ids = filter_fatwa_results_openai(prompt)
            
            if filtered_ids:
                global_ids = [start + fid for fid in filtered_ids]
                found_filtered_ids.extend(global_ids)
                logging.info(f"✅ Appended {len(global_ids)} global filtered IDs from chunk {i+1}")
            else:
                logging.info(f"🚫 No relevant results in chunk {i+1}")

        # Build full global document list before chunking
        all_documents_with_metadata = [
            {
                'text': doc.page_content,
                'metadata': doc.metadata,
                'original_score': score
            }
            for doc, score in raw_results
        ]
        
        # After filtering is done:
        documents_with_metadata = [
            all_documents_with_metadata[i] for i in found_filtered_ids if 0 <= i < len(all_documents_with_metadata)
        ]

        if not documents_with_metadata:
            logging.warning(
                "⚠️ All results below score threshold (5). Returning empty.")
            results = []
        else:
            scores_only = [r['original_score']
                           for r in documents_with_metadata]

            percentages = [int(s * 100) for s in scores_only]

            for i, r in enumerate(documents_with_metadata):
                r['percentage'] = percentages[i]

            results_with_percentage = [
                {
                    'text': r['text'],
                    'id': int(r['metadata'].get('id', None)),
                    'fatwa_id': r['metadata'].get('fatwa_id', None),
                    'chunk_type': r['metadata'].get('chunk_type', None),
                    'manual_added': r['metadata'].get('manual_added', None),
                    'score': round(r['original_score'], 4),
                    'percentage': r['percentage'],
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
                logging.info(
                    "🔝 Max score under threshold; returning top 2 results only.")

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
