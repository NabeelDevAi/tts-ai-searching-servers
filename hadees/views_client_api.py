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
from math import ceil
import ast

from utils import refine_user_search_query, calculate_tokens, filter_prompt, filter_results

from langchain_openai import OpenAIEmbeddings
import config

from functools import wraps
from rest_framework.throttling import ScopedRateThrottle
from langchain.vectorstores import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny
from qdrant_client.http import models as rest

logging.basicConfig(
    filename='app.log',
    filemode='a',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)

embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY_FATWA_SEARCH)
client = QdrantClient(host=config.QDRANT_HOST, api_key=config.QDRANT_API_KEY, port=config.QDRANT_PORT)
vector_store = Qdrant( client=client, collection_name=config.HADEES_INDEX_NAME, embeddings=embeddings)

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
def search_api(request):
    """
    Search API
    -------------------------
    """
    logging.info(
        "----------------------------------- NEW SEARCH REQUEST -----------------------------------")

    raw_query = request.data.get('query', None)
    request_lang = request.data.get('lang', None)
    lang = "English" if request_lang == "en" else "Arabic" if request_lang == "ar" else "Urdu"
    query = sanitize_query_input(raw_query)
    results = []
    overall_score_threshold = 10

    if not query:
        logging.warning("❌ Invalid or empty query after sanitization.")
        return Response({'error': 'Invalid or empty query provided.'}, status=400)

    query = query.replace("\n", " ").strip()

    try:
        
        logging.info(f"🔍 Starting search for query: '{query}'")
        
        org_query_token = calculate_tokens(query)

        simplified_query, simplified_query_token, simplified_query_response_token, refined_query_prompt_token = refine_user_search_query(query,lang)
        logging.info(f"simplified_query {simplified_query}")
        
        # === Step 2: Perform similarity search ===
        
        raw_results = vector_store.similarity_search_with_relevance_scores(
            simplified_query,
            k=50,
            filter=Filter(
                    must=[
                        FieldCondition(
                            key="metadata.chunkType",
                            match=MatchAny(any=[1, 2, 3])
                        )
                    ]
                )
        )
        
        logging.info(
            f"🔎 Vector search completed. {len(raw_results)} raw results retrieved.")

        if not raw_results:
            logging.warning("⚠️ No results retrieved from index.")
            return Response({
                'results': [],
                'query': query,
                'simplified_query': simplified_query,
            }, status=200)
            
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

            # Prepare prompt for this chunk
            prompt = filter_prompt(
                documents_with_metadata, simplified_query)
            
            filter_token += calculate_tokens(prompt)

            # Call OpenAI to filter
            filtered_ids, filter_response_token = filter_results(prompt)
            logging.info(f"🧲 Filtered IDs from chunk {i+1}: {filtered_ids}")

            if filtered_ids:
                break  # Stop after first match

        documents_with_metadata = [
            documents_with_metadata[i] for i in filtered_ids if 0 <= i < len(documents_with_metadata)
        ]

        logging.info(f"🔒 Filtered documents retrieved: {len(documents_with_metadata)}")
        
        # documents_with_metadata = raw_results_filtered
        
        if not documents_with_metadata:
            logging.warning("No relevant results found after filtering.")
            results = []
        else:
            results = [
                {
                    'text': r['text'],
                    'chunkId': int(r['metadata'].get('chunkId', None)),
                    'chunkType': r['metadata'].get('chunkType', None),
                    'hadees_id': r['metadata'].get('hadees_id', None),
                    'hadees_no': r['metadata'].get('hadees_no', None),
                    'book_name': r['metadata'].get('book_name', None),
                    'vol_number': r['metadata'].get('vol_number', None),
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
            prompt = filter_prompt(
                documents_with_metadata, simplified_query)

            # Call OpenAI to filter
            filtered_ids, response_token = filter_results(prompt)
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
                    'chunkId': int(r['metadata'].get('chunkId', None)),
                    'chunkType': r['metadata'].get('chunkType', None),
                    'ayatId': r['metadata'].get('ayatId', None),
                    'ayatNumber': r['metadata'].get('ayatNumber', None),
                    'paraId': r['metadata'].get('paraId', None),
                    'surahId': r['metadata'].get('surahId', None),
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


