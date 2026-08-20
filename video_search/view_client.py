from django.shortcuts import render, redirect
import tempfile
import requests
from django.contrib import messages
# from .forms import VideoURLForm
# from .models import Video
import os
import tempfile
import whisper
import json
import re
import threading
from urllib.parse import urlparse
import datetime

from utils import get_openai_response_summary_transcript, generate_prompt_openai_summary_transcript
from utils import filter_fatwa_results_openai, filter_fatwa_results_openai_prompt, preprocess

from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status

import logging

import config

from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from langchain_core.documents import Document
from django.http import HttpResponse

from threading import Lock
from qdrant_client import models, QdrantClient
from langchain.vectorstores import Qdrant
from qdrant_client.models import Filter, FieldCondition, MatchValue

active_media_ids = set()
active_media_lock = Lock()

logging.basicConfig(
    filename='app.log',
    filemode='a',
    level=logging.INFO,
    format='%(message)s',
    encoding='utf-8'
)

embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY_VIDEO_SEARCH)
client = QdrantClient(host=config.QDRANT_HOST, api_key=config.QDRANT_API_KEY, port=config.QDRANT_PORT)
vector_store = Qdrant(client=client, collection_name=config.VIDEO_SEARCH_INDEX_NAME, embeddings=embeddings)

import subprocess
import json


def sanitize_query_input(query, max_length=100):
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

@api_view(['POST'])
def media_search_api(request):
    """
    Media Search API
    -------------------------
    This API endpoint allows users to search for media content using vector search and OpenAI embeddings.
    It includes re-ranking using a cross-encoder model and supports pagination.
    """
    logging.info(
        "----------------------------------- NEW SEARCH REQUEST -----------------------------------")

    raw_query = request.data.get('query', None)
    query = sanitize_query_input(raw_query)
    results = []
    overall_score_threshold = 10

    if not query:
        logging.warning("❌ Invalid or empty query after sanitization.")
        return Response({'error': 'Invalid or empty query provided.'}, status=400)

    query = query.replace("\n", " ").strip()

    try:
        logging.info(f"🔍 Starting search for query: '{query}'")

        # === Step 2: Perform similarity search ===
        
        raw_results = vector_store.similarity_search_with_relevance_scores(
            query,
            k=50,
        )
        
        logging.info(f"🔎 Vector search completed. {len(raw_results)} raw results retrieved.")

        if not raw_results:
            logging.warning("⚠️ No results retrieved from Pinecone search.")
            return Response({
                'results': [],
                'query': query,
            }, status=200)
            
        # get all the scores from the raw results
        scores_only = [score for _, score in raw_results]
        percentages = [int(s * 100) for s in scores_only]

        raw_results_with_percentage = [
            {
                'transcript': doc.page_content,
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
        
        logging.info(raw_results_filtered)

        if not raw_results_filtered:
            logging.warning("No relevant results found after filtering.")
            results = []
        else:
            results = [
                {
                    'transcript': r['transcript'],
                    'score': round(r['original_score'], 4),
                    'percentage': r['percentage'],
                    'id': int(r['metadata'].get('_id', None)),
                    'media_id': int(r['metadata'].get('media_id', None)),
                    'transcript_id': int(r['metadata'].get('transcript_id', None))
                }
                for r in raw_results_filtered
            ]

        logging.info(f"results: {results}")

    except Exception as e:
        logging.error(f"❗ Internal error occurred: {str(e)}", exc_info=True)
        return Response({'error': 'An internal server error occurred. Please try again later.'}, status=500)

    # === Step 7: Final Response ===
    return Response({
        'results': results,
        'query': query,
    }, status=200)
    


# @api_view(['POST'])
# def media_search_api(request):
#     """
#     Pinecone Media Search API
#     -------------------------
#     This API endpoint allows users to search the Media index using Pinecone vector search and OpenAI embeddings.
#     It includes re-ranking using a cross-encoder model and supports pagination.
#     """
#     query = request.data.get('query', None)
#     # page = int(request.data.get('page', 1))
#     results = []
#     overall_score_threshold = 50
#     # can_next_page = False

#     logging.info("---------- NEW SEARCH REQUEST ----------")

#     if not query:
#         logging.warning("❌ Missing required parameter: 'query'")
#         return Response({'error': 'Query parameter is required.'}, status=400)

#     try:
#         logging.info(f"🔍 Starting search for query: '{query}'")

#         # === Step 2: Perform similarity search ===
#         raw_results = vector_store.similarity_search_with_relevance_scores(
#             query, k=50)
#         logging.info(
#             f"🔎 Vector search completed. {len(raw_results)} raw results retrieved.")

#         if not raw_results:
#             logging.warning("⚠️ No results retrieved from Pinecone search.")
#             return Response({
#                 'results': [],
#                 'query': query,
#                 # 'current_page': page,
#                 # 'can_next_page': False,
#             }, status=200)

#         logging.info(f"🔎 Raw results. {raw_results} ")
#         # === Step 3: Prepare data for re-ranking ===
#         documents_with_metadata = [
#             {
#                 'text': doc.page_content,
#                 'metadata': doc.metadata,
#                 'id': doc.id,
#                 'original_score': score
#             }
#             for doc, score in raw_results
#         ]

#         logging.info(f"Documents with metadata: {documents_with_metadata}")
#         logging.info(
#             f"Documents with metadata Type: {type(documents_with_metadata)}")

#         logging.info(
#             "---------------------------------------------------------------------------")

#         prompt = filter_fatwa_results_openai_prompt(
#             documents_with_metadata, query)

#         logging.info(f"Prompt: {prompt}")

#         logging.info(
#             "---------------------------------------------------------------------------")

#         filtered_ids = filter_fatwa_results_openai(prompt)

#         logging.info(f"Filtered IDS - {filtered_ids}")

#         if len(filtered_ids) == 0:
#             logging.warning("⚠️ No valid filtered IDs found.")
#             return Response({
#                 'results': [],
#                 'query': query,
#                 # 'current_page': page,
#                 # 'can_next_page': False,
#             }, status=200)

#         logging.info(
#             "---------------------------------------------------------------------------")

#         documents_with_metadata = [
#             documents_with_metadata[i] for i in filtered_ids if 0 <= i < len(documents_with_metadata)
#         ]

#         logging.info(f"Documents with metadata: {documents_with_metadata}")
#         logging.info(
#             f"Documents with metadata Type: {type(documents_with_metadata)}")

#         logging.info(
#             "---------------------------------------------------------------------------")

#         if not documents_with_metadata:
#             logging.warning(
#                 "⚠️ All results below score threshold (5). Returning empty.")
#             results = []
#         else:
#             scores_only = [r['original_score']
#                            for r in documents_with_metadata]
#             min_score = min(scores_only)
#             max_score = max(scores_only)

#             if max_score == min_score:
#                 percentages = [100] * len(scores_only)
#             else:
#                 percentages = [
#                     int(((s - min_score) / (max_score - min_score)) * 100)
#                     for s in scores_only
#                 ]

#             for i, r in enumerate(documents_with_metadata):
#                 r['percentage'] = percentages[i]

#             results_with_percentage = [
#                 {
#                     'transcript': r['text'],
#                     'score': round(r['original_score'], 4),
#                     'percentage': r['percentage'],
#                     'id': int(r['id']),
#                     'media_id': int(r['metadata'].get('media_id', None)),
#                     'transcript_id': int(r['metadata'].get('transcript_id', None))
#                 }
#                 for r in documents_with_metadata
#             ]

#             logging.info(f"🎯 Highest score percentage: {max(percentages)}")

#             # === Step 6: Pagination & Filtering ===
#             if max(percentages) > overall_score_threshold:
#                 filtered_results = [
#                     r for r in results_with_percentage if r['percentage'] > overall_score_threshold
#                 ]
#                 # start = (page - 1) * 10
#                 # page_results = filtered_results[start:start + 11]
#                 # can_next_page = len(page_results) >= 11
#                 # results = page_results[:10]
#                 results = filtered_results
#                 logging.info(
#                     f"📄 Returning paginated results: Results - {results}")
#             else:
#                 results = results_with_percentage[:5]
#                 # can_next_page = False
#                 logging.info(
#                     "🔝 Max score under threshold; returning top 2 results only.")

#     except Exception as e:
#         logging.error(f"❗ Internal error occurred: {str(e)}", exc_info=True)
#         return Response({'error': 'An internal server error occurred. Please try again later.'}, status=500)

#     # === Step 7: Final Response ===
#     return Response({
#         'results': results,
#         'query': query,
#         # 'current_page': page,
#         # 'can_next_page': can_next_page,
#     }, status=200)
