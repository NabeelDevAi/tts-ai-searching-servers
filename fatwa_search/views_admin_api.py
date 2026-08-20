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

from utils import preprocess, split_by_separators, is_garbage, smart_merge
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
from qdrant_client import models, QdrantClient

logging.basicConfig(
    filename='app.log',
    filemode='a',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)

embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY_FATWA_SEARCH)
# pc = Pinecone(api_key=config.PINECONE_API_KEY)
# index = pc.Index("fatwa-index-3072-v1")
# vector_store = PineconeVectorStore(index=index, embedding=embeddings)
client = QdrantClient(host=config.QDRANT_HOST, api_key=config.QDRANT_API_KEY, port=config.QDRANT_PORT)
vector_store = Qdrant( client=client, collection_name=config.FATWA_SEARCH_INDEX_NAME, embeddings=embeddings)

# @api_view(["POST"])
# def create_fatwa_chunks_api(request):
#     try:
#         input_text = request.data.get("text_input", "")

#         if input_text is None:
#             return Response({
#                 "error": "Missing 'text_input' in request body."
#             }, status=status.HTTP_400_BAD_REQUEST)

#         if not isinstance(input_text, str):
#             return Response({
#                 "error": "'text_input' must be a string."
#             }, status=status.HTTP_400_BAD_REQUEST)

#         chunks = []

#         delimiter = "\n"
#         raw_chunks = [chunk.strip()
#                       for chunk in input_text.split(delimiter) if chunk.strip()]

#         cleaned_chunks = []
#         bracket_pattern = re.compile(r"^\([^()]*\)$")

#         for chunk in raw_chunks:
#             if bracket_pattern.match(chunk):
#                 if cleaned_chunks:
#                     cleaned_chunks[-1] += " " + chunk  # append to previous
#                     # store this as garbage
#                     cleaned_chunks.append({"text": chunk, "is_garbage": True})
#                 else:
#                     # no previous chunk, still append as garbage alone
#                     cleaned_chunks.append({"text": chunk, "is_garbage": True})
#             else:
#                 cleaned_chunks.append(chunk)

#         # Garbage marking based on patterns
#         def is_garbage(chunk: str) -> bool:
#             chunk = chunk.strip()

#             garbage_patterns = [
#                 "<",
#                 "الصَّوَابِ",
#                 "ِ اَللّٰھُمَّ ھِدَایَۃَ الْحَقِّ وَالصَّوَابِ",
#                 "عصبہ",
#                 "ــــ",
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

#             fatwa_endings = [
#                 "وَاللہُ اَعْلَمُ  عَزَّوَجَلَّ  وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
#                 "وَاللہُ اَعْلَمُ   عَزَّوَجَلَّ   وَ رَسُوْلُہٗ اَعْلَم   صَلَّی اللّٰہُ عَلَیْہِ واٰلِہٖ وَسَلَّم",
#                 "وَاللہُ اَعْلَمُ عزّوجل وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
#                 "وَاللہُ اَعْلَمُ  عَزَّوَجَلّ  وَ رَسُوْلُہٗ اَعْلَم   صلَّی اللہ علیہ واٰلہٖ وسلَّم",
#                 "وَاللہُ اَعْلَمُ عَزَّوَجَلّ وَ رَسُوْلُہٗ اَعْلَم صلَّی اللہ علیہ واٰلہٖ وسلَّم",
#                 "واللہ اعلم عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
#                 "واللہ اعلم  عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
#                 "اٰمِیْن بِجَاہِ النَّبِیِّ الْاَمِیْن صلَّی اللہ تعالٰی علیہ واٰلہٖ وسلَّم",
#                 "و اللہ اعلم عزوجل ورسولہ اعلم   صلی اللہ تعالیٰ علیہ وآلہ وسلم"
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

#         # Build chunks with garbage tag and skip garbage
#         final_chunks = []
#         for chunk in cleaned_chunks:
#             if isinstance(chunk, dict):
#                 continue  # skip bracketed garbage dicts
#             if not is_garbage(chunk):
#                 final_chunks.append({
#                     'text': chunk,
#                     'is_garbage': False
#                 })

#         return Response({
#             'chunks': final_chunks,
#             'input_text': input_text
#         }, status=status.HTTP_200_OK)
#     except Exception as e:
#         return Response({
#             "error": "An unexpected error occurred.",
#             "details": str(e)
#         }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)



@api_view(["POST"])
def create_fatwa_chunks_api(request):
    try:
        logging.info(
            "------------------ Fatwa Chunking API called ------------------")
        input_text = request.data.get("text_input", "")

        if input_text is None:
            return Response({
                "error": "Missing 'text_input' in request body."
            }, status=status.HTTP_400_BAD_REQUEST)

        if not isinstance(input_text, str):
            return Response({
                "error": "'text_input' must be a string."
            }, status=status.HTTP_400_BAD_REQUEST)

        # Step 1: Split by primary separators
        logging.info("Step 1: Splitting input text using primary separators...")
        initial_chunks = split_by_separators(input_text, config.PRIMARY_SEPARATORS)
        logging.info(f"  - Found {len(initial_chunks)} initial chunks.")

        # Step 2: Filter out garbage chunks
        clean_chunks = []
        garbage_chunks = []
        for chunk in initial_chunks:
            if is_garbage(chunk):
                garbage_chunks.append(chunk)
            else:
                clean_chunks.append(chunk)

        logging.info(f"  - Step 2: {len(clean_chunks)} clean chunks remain after garbage removal.")

        # Step 3: Smart merge clean chunks using secondary separators
        logging.info("Step 3: Smart merging clean chunks...")
        merged_chunks = smart_merge(clean_chunks, config.SECONDARY_SEPARATORS)
        logging.info(f"  - Step 3: Smart merged into {len(merged_chunks)} final chunks.")

        # Step 4: Build response
        final_chunks = [{"text": chunk, "is_garbage": False} for chunk in merged_chunks]
        final_chunks.extend([{"text": g, "is_garbage": True} for g in garbage_chunks])

        return Response({
            "chunks": final_chunks,
            "clean_chunks_count": len(merged_chunks),
            "garbage_chunks_count": len(garbage_chunks),
            "input_text": input_text
        }, status=status.HTTP_200_OK)
    except Exception as e:
        return Response({
            "error": "An unexpected error occurred.",
            "details": str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)



@api_view(["POST"])
def index_fatwa_api(request):
    """
    API to manage indexing and deletion of fatwas in Pinecone vector store.
    """
    try:
        logging.info(
            "------------------ Fatwa indexing API called ------------------")

        # Extract data from request
        data = request.data
        logging.info(f"Request data received: {data}")

        # Expecting a list of chunks (each as a dict)
        chunks = data.get("chunks", [])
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
        logging.info("Pinecone and embeddings initialized successfully.")

        logging.info(f"Chunk data: {chunks}")

        results = []

        if ids_to_delete:
            for i, id in enumerate(ids_to_delete):
                logging.info(f"Processing deletion request for chunk {i + 1}/{len(ids_to_delete)}...")

                if not id:
                    logging.error("Deletion failed: Missing ID in chunk.")
                    return Response({"success": False, "message": "ID is required for deletion."}, status=status.HTTP_400_BAD_REQUEST)

                client.delete(collection_name=config.FATWA_SEARCH_INDEX_NAME, points_selector=models.PointIdsList(points=[int(id)]))
                
                logging.info(f"Fatwa deleted successfully. ID: {id}")
                results.append({"id": id, "action": "deleted"})
        else:
            logging.info("No deletion requested. Proceeding with indexing...")

        if chunks:
            logging.info("Processing chunks for indexing...")
            for i, chunk_data in enumerate(chunks):
                logging.info(
                    f"Processing chunk for indexing {i + 1}/{len(chunks)}...")

                # else:
                chunk_text = chunk_data.get("chunk")
                id = chunk_data.get("id")

                if not chunk_text:
                    logging.warning(
                        f"No chunk text found for ID: {id}. Skipping indexing.")
                    continue

                if int(chunk_data.get("is_indexed")) == 1:
                    logging.info(
                        f"Chunk with ID: {id} is already indexed. Skipping.")
                    continue

                logging.debug(f"Preprocessing chunk text for ID: {id}")
                chunk_text = preprocess(chunk_text)

                # validate metadata not null or empty or none
                if (
                    "fatwa_id" not in chunk_data or chunk_data["fatwa_id"] is None or
                    "chunk_type" not in chunk_data or chunk_data["chunk_type"] is None or
                    "lang" not in chunk_data or chunk_data["lang"] is None or
                    "manual_added" not in chunk_data or chunk_data["manual_added"] is None
                ):
                    logging.error(f"Missing metadata for chunk with ID: {id}.")
                    return Response({"success": False, "message": "Metadata fields are required."},
                                    status=status.HTTP_400_BAD_REQUEST)

                metadata = {
                    "id": id,
                    "fatwa_id": chunk_data.get("fatwa_id"),
                    "chunk_type": chunk_data.get("chunk_type"),
                    "lang": chunk_data.get("lang"),
                    "manual_added": chunk_data.get("manual_added")
                }
                
                payload_data = {
                    'page_content': chunk_text,
                    'metadata' : metadata,
                }
                
                vectors = embeddings.embed_documents([chunk_text])
                
                point = models.PointStruct(
                    id=int(id),
                    vector=vectors[0],
                    payload=payload_data
                )
                
                client.upsert(
                    collection_name=config.FATWA_SEARCH_INDEX_NAME,
                    points=[point]
                )

                logging.info(f"Fatwa indexed successfully. ID: {id}")
                results.append({"id": id, "action": "indexed", "vector": vectors[0]})
        else:
            logging.warning("No chunks found for indexing.")

        logging.info("All chunks processed successfully.")
        return Response({"success": True, "results": results}, status=status.HTTP_200_OK)

    except Exception as e:
        logging.exception(
            "Error occurred while processing the fatwa indexing API.")
        return Response({"success": False, "message": str(e)},
                        status=status.HTTP_500_INTERNAL_SERVER_ERROR)




@api_view(["POST"])
def index_fatwa_api_langchain(request):
    """
    API to manage indexing and deletion of fatwas in Pinecone vector store.
    """
    try:
        logging.info(
            "------------------ Fatwa indexing API called ------------------")

        # Extract data from request
        data = request.data
        logging.info(f"Request data received: {data}")

        # Expecting a list of chunks (each as a dict)
        chunks = data.get("chunks", [])
        to_be_deleted = data.get("to_be_deleted", {})
        ids_to_delete = []

        if not chunks and not to_be_deleted:
            logging.warning("No chunks or deletion request found in request.")
            return Response({"success": False, "message": "Chunks list or deletion request is required."},
                            status=status.HTTP_400_BAD_REQUEST)

        if to_be_deleted:
            ids_to_delete = to_be_deleted.get("ids", [])

        logging.info(f"Chunks to be deleted: {ids_to_delete}")

        logging.info(
            "Initializing Pinecone vector store and OpenAI embeddings...")
        # embeddings = OpenAIEmbeddings(
        #     model="text-embedding-3-large", api_key=config.OPENAI_API_KEY
        # )
        # pc = Pinecone(api_key=config.PINECONE_API_KEY)
        # index = pc.Index("fatwa-3072-v4-test")
        # vector_store = PineconeVectorStore(index=index, embedding=embeddings)
        logging.info("Pinecone and embeddings initialized successfully.")

        logging.info(f"Chunk data: {chunks}")

        results = []

        if ids_to_delete:
            for i, id in enumerate(ids_to_delete):
                logging.info(
                    f"Processing deletion request for chunk {i + 1}/{len(ids_to_delete)}...")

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
                logging.info(
                    f"Processing chunk for indexing {i + 1}/{len(chunks)}...")

                # else:
                chunk_text = chunk_data.get("chunk")
                id = chunk_data.get("id")

                if not chunk_text:
                    logging.warning(
                        f"No chunk text found for ID: {id}. Skipping indexing.")
                    continue

                if int(chunk_data.get("is_indexed")) == 1:
                    logging.info(
                        f"Chunk with ID: {id} is already indexed. Skipping.")
                    continue

                logging.debug(f"Preprocessing chunk text for ID: {id}")
                chunk_text = preprocess(chunk_text)

                # validate metadata not null or empty or none
                if (
                    "fatwa_id" not in chunk_data or chunk_data["fatwa_id"] is None or
                    "chunk_type" not in chunk_data or chunk_data["chunk_type"] is None or
                    "manual_added" not in chunk_data or chunk_data["manual_added"] is None
                ):
                    logging.error(f"Missing metadata for chunk with ID: {id}.")
                    return Response({"success": False, "message": "Metadata fields are required."},
                                    status=status.HTTP_400_BAD_REQUEST)

                metadata = {
                    "id": id,
                    "fatwa_id": chunk_data.get("fatwa_id"),
                    "chunk_type": chunk_data.get("chunk_type"),
                    "manual_added": chunk_data.get("manual_added")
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
        logging.exception(
            "Error occurred while processing the fatwa indexing API.")
        return Response({"success": False, "message": str(e)},
                        status=status.HTTP_500_INTERNAL_SERVER_ERROR)
