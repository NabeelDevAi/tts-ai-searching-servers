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

active_media_ids = set()
active_media_lock = Lock()

logging.basicConfig(
    filename='app.log',
    filemode='a',
    level=logging.INFO,
    format='%(message)s',
    encoding='utf-8'
)

embeddings = OpenAIEmbeddings(
    model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY_VIDEO_SEARCH)
pc = Pinecone(api_key=config.VIDEO_SEARCH_PINECONE_API_KEY)
index = pc.Index(config.VIDEO_SERACH_INDEX_NAME)
vector_store = PineconeVectorStore(index=index, embedding=embeddings)


import subprocess
import json

def get_video_duration(url):
    try:
        cmd = [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'json',
            url
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        output = json.loads(result.stdout)
        duration = float(output['format']['duration'])
        return duration  # in seconds
    except Exception as e:
        logging.error(f"Failed to get video duration: {e}")
        return None


def process_transcription(media_id, url):
    try:
        logging.info(f"[{media_id}] Starting transcription process...")

        # Step 1: Download the video
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()

            tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    tmp.write(chunk)
            tmp.close()
        except Exception as download_err:
            raise Exception(f"Video download failed: {download_err}")

        # Step 2: Transcribe using Whisper
        try:
            model = whisper.load_model("large")
            result = model.transcribe(tmp.name, language="urdu")

            segments = result.get("segments", [])
            original_transcript = [
                {
                    "start": round(seg["start"], 2),
                    "end": round(seg["end"], 2),
                    "text": seg["text"]
                } for seg in segments
            ]
        except Exception as whisper_err:
            raise Exception(f"Whisper transcription failed: {whisper_err}")
        finally:
            os.remove(tmp.name)

        # Step 3: Post transcript back to Laravel
        try:
            payload = {
                "media_id": media_id,
                "secure_channel_access_point": "DA6EF364FF47DC6933717984F8513",
                "status": "completed",
                "transcript": original_transcript
            }

            logging.info(f"[{media_id}] Posting transcript to Laravel.")
            laravel_response = requests.post(
                config.TRANSCRIPT_POST_API_LARAVEL_URL,
                json=payload,
                timeout=30,
                headers={"Content-Type": "application/json"}
            )

            if laravel_response.status_code != 200:
                raise Exception(
                    f"Failed to post transcript. Status code: {laravel_response.status_code}, Response: {laravel_response.text}")

            logging.info(f"[{media_id}] Transcript posted successfully.")

        except Exception as post_err:
            raise Exception(
                f"Posting transcript to Laravel failed: {post_err}")
        finally:
            with active_media_lock:
                active_media_ids.discard(media_id)

    except Exception as e:
        # Final catch-all to log and send fail payload
        logging.exception(f"[{media_id}] Transcription failed: {e}")
        fail_payload = {
            "media_id": media_id,
            "status": "failed",
            "error": str(e)
        }

        try:
            requests.post(
                config.TRANSCRIPT_POST_API_LARAVEL_URL,
                json=fail_payload,
                timeout=30,
                headers={"Content-Type": "application/json"}
            )
        except Exception as post_error:
            logging.error(
                f"[{media_id}] Failed to post failure to Laravel: {post_error}")

        raise


@api_view(['POST'])
def transcribe_and_summarize(request):
    try:
        media_id = request.data.get('media_id')
        url = request.data.get('url')
        
        with active_media_lock:
            if media_id in active_media_ids:
                return Response(
                    {'status': 'error', 'message': 'This media_id is already being processed'},
                    status=status.HTTP_409_CONFLICT
                )
            active_media_ids.add(media_id)


        # Check for missing fields
        if media_id is None or url is None:
            return Response(
                {'status': 'error', 'message': 'media_id and url are required'},
                status=status.HTTP_400_BAD_REQUEST
            )

        # Validate media_id is integer
        try:
            media_id = int(media_id)
        except ValueError:
            return Response(
                {'status': 'error', 'message': 'media_id must be an integer'},
                status=status.HTTP_400_BAD_REQUEST
            )

        # Validate url is string
        if not isinstance(url, str):
            return Response(
                {'status': 'error', 'message': 'url must be a string'},
                status=status.HTTP_400_BAD_REQUEST
            )

        # Validate url format and domain
        parsed_url = urlparse(url)
        if not (parsed_url.scheme in ['http', 'https'] and parsed_url.netloc):
            return Response(
                {'status': 'error', 'message': 'Invalid URL format'},
                status=status.HTTP_400_BAD_REQUEST
            )

        # Validate URL domain and extension
        if not url.startswith('https://data2.dawateislami.net/') or not url.endswith('.mp4'):
            return Response(
                {'status': 'error',
                    'message': 'URL must be a valid mp4 file from data2.dawateislami.net'},
                status=status.HTTP_400_BAD_REQUEST
            )
            
        # Get video duration
        duration = get_video_duration(url)
        if duration is None:
            return Response(
                {'status': 'error', 'message': 'Could not extract video duration'},
                status=status.HTTP_400_BAD_REQUEST
            )
            
        # Estimate time (5x duration)
        estimated_time = duration * 5
        formatted_time = str(datetime.timedelta(seconds=int(estimated_time)))

        # Fire and forget thread
        thread = threading.Thread(
            target=process_transcription, args=(media_id, url), daemon=True)
        thread.start()
        
        return Response({'status': 'accepted', 'estimated_time_seconds': estimated_time, 'estimated_time_readable': formatted_time}, status=status.HTTP_202_ACCEPTED)

    except Exception as e:
        logging.error(f"Something went wrong, error: {e}")
        return Response(
            {'status': 'error', 'message': 'Internal Server Error Occurred'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


# @api_view(['POST'])
# def transcribe_and_summarize(request):
#     logging.info("Received POST request for transcription and summarization.")

#     url = request.data.get('url')
#     media_id = request.data.get('media_id')
#     logging.info(f"Video URL received: {url}")
#     logging.info(f"Media ID received: {media_id}")

#     if not url:
#         logging.error("URL is missing from request.")
#         return Response({'error': 'URL is required'}, status=status.HTTP_400_BAD_REQUEST)

#     try:
#         # Download the video
#         logging.info("Starting video download...")
#         response = requests.get(url, stream=True, timeout=60)
#         response.raise_for_status()
#         logging.info("Video download successful.")

#         tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
#         logging.info(f"Temporary file created: {tmp.name}")

#         for chunk in response.iter_content(chunk_size=1024 * 1024):
#             if chunk:
#                 tmp.write(chunk)
#         tmp.close()
#         logging.info("Video successfully written to temporary file.")

#         # Transcription with Whisper
#         logging.info("Loading Whisper model...")
#         model = whisper.load_model("large")
#         logging.info("Model loaded. Starting transcription...")
#         result = model.transcribe(tmp.name, language="urdu")
#         logging.info("Transcription complete.")

#         segments = result.get("segments", [])
#         original_transcript = [
#             {
#                 "start": round(seg["start"], 2),
#                 "end": round(seg["end"], 2),
#                 "text": seg["text"]
#             } for seg in segments
#         ]

#         logging.info("Transcript segments extracted successfully.")

#         logging.info(f"Number of segments: {len(segments)}")
#         logging.info(f"Segments: {segments}")

#         # Clean up
#         os.remove(tmp.name)
#         logging.info("Temporary file deleted.")

#         return Response({
#             "status": "success",
#             "original_transcript": original_transcript
#         })

#     except Exception as e:
#         logging.exception(f"An error occurred during transcription or summarization. -- {e}")
#         return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['POST'])
def media_search_api(request):
    """
    Pinecone Media Search API
    -------------------------
    This API endpoint allows users to search the Media index using Pinecone vector search and OpenAI embeddings.
    It includes re-ranking using a cross-encoder model and supports pagination.
    """
    query = request.data.get('query', None)
    # page = int(request.data.get('page', 1))
    results = []
    overall_score_threshold = 50
    # can_next_page = False

    logging.info("---------- NEW SEARCH REQUEST ----------")

    if not query:
        logging.warning("❌ Missing required parameter: 'query'")
        return Response({'error': 'Query parameter is required.'}, status=400)

    try:
        logging.info(f"🔍 Starting search for query: '{query}'")

        # === Step 2: Perform similarity search ===
        raw_results = vector_store.similarity_search_with_relevance_scores(
            query, k=50)
        logging.info(
            f"🔎 Vector search completed. {len(raw_results)} raw results retrieved.")

        if not raw_results:
            logging.warning("⚠️ No results retrieved from Pinecone search.")
            return Response({
                'results': [],
                'query': query,
                # 'current_page': page,
                # 'can_next_page': False,
            }, status=200)

        logging.info(f"🔎 Raw results. {raw_results} ")
        # === Step 3: Prepare data for re-ranking ===
        documents_with_metadata = [
            {
                'text': doc.page_content,
                'metadata': doc.metadata,
                'id': doc.id,
                'original_score': score
            }
            for doc, score in raw_results
        ]

        logging.info(f"Documents with metadata: {documents_with_metadata}")
        logging.info(
            f"Documents with metadata Type: {type(documents_with_metadata)}")

        logging.info(
            "---------------------------------------------------------------------------")

        prompt = filter_fatwa_results_openai_prompt(
            documents_with_metadata, query)

        logging.info(f"Prompt: {prompt}")

        logging.info(
            "---------------------------------------------------------------------------")

        filtered_ids = filter_fatwa_results_openai(prompt)

        logging.info(f"Filtered IDS - {filtered_ids}")

        if len(filtered_ids) == 0:
            logging.warning("⚠️ No valid filtered IDs found.")
            return Response({
                'results': [],
                'query': query,
                # 'current_page': page,
                # 'can_next_page': False,
            }, status=200)

        logging.info(
            "---------------------------------------------------------------------------")

        documents_with_metadata = [
            documents_with_metadata[i] for i in filtered_ids if 0 <= i < len(documents_with_metadata)
        ]

        logging.info(f"Documents with metadata: {documents_with_metadata}")
        logging.info(
            f"Documents with metadata Type: {type(documents_with_metadata)}")

        logging.info(
            "---------------------------------------------------------------------------")

        if not documents_with_metadata:
            logging.warning(
                "⚠️ All results below score threshold (5). Returning empty.")
            results = []
        else:
            scores_only = [r['original_score']
                           for r in documents_with_metadata]
            min_score = min(scores_only)
            max_score = max(scores_only)

            if max_score == min_score:
                percentages = [100] * len(scores_only)
            else:
                percentages = [
                    int(((s - min_score) / (max_score - min_score)) * 100)
                    for s in scores_only
                ]

            for i, r in enumerate(documents_with_metadata):
                r['percentage'] = percentages[i]

            results_with_percentage = [
                {
                    'transcript': r['text'],
                    'score': round(r['original_score'], 4),
                    'percentage': r['percentage'],
                    'id': int(r['id']),
                    'media_id': int(r['metadata'].get('media_id', None)),
                    'transcript_id': int(r['metadata'].get('transcript_id', None))
                }
                for r in documents_with_metadata
            ]

            logging.info(f"🎯 Highest score percentage: {max(percentages)}")

            # === Step 6: Pagination & Filtering ===
            if max(percentages) > overall_score_threshold:
                filtered_results = [
                    r for r in results_with_percentage if r['percentage'] > overall_score_threshold
                ]
                # start = (page - 1) * 10
                # page_results = filtered_results[start:start + 11]
                # can_next_page = len(page_results) >= 11
                # results = page_results[:10]
                results = filtered_results
                logging.info(
                    f"📄 Returning paginated results: Results - {results}")
            else:
                results = results_with_percentage[:5]
                # can_next_page = False
                logging.info(
                    "🔝 Max score under threshold; returning top 2 results only.")

    except Exception as e:
        logging.error(f"❗ Internal error occurred: {str(e)}", exc_info=True)
        return Response({'error': 'An internal server error occurred. Please try again later.'}, status=500)

    # === Step 7: Final Response ===
    return Response({
        'results': results,
        'query': query,
        # 'current_page': page,
        # 'can_next_page': can_next_page,
    }, status=200)


def process_indexing(transcriptions, ids_to_delete):
    results = []

    try:
        if ids_to_delete:
            for i, id in enumerate(ids_to_delete):
                logging.info(
                    f"Deleting transcript {i + 1}/{len(ids_to_delete)}...")
                if id:
                    vector_store.delete(ids=[str(id)])
                    results.append({"id": id, "action": "deleted"})
                else:
                    logging.warning("Empty ID found in deletion list.")

        if transcriptions:
            for i, transcriptions_record in enumerate(transcriptions):
                transcript_text = transcriptions_record.get("transcript")
                transcript_id = transcriptions_record.get("transcript_id")
                media_id = transcriptions_record.get("media_id")

                if not transcript_text or not transcript_id or not media_id:
                    logging.warning(
                        f"Skipping transcript due to missing metadata (ID: {transcript_id})")
                    continue

                if int(transcriptions_record.get("is_indexed")) == 1:
                    logging.info(f"Transcript with ID: {transcript_id} is already indexed.")
                    logging.info(f"Deleting transcript ID: {transcript_id}")
                    
                    # vector_store.delete(ids=[str(transcript_id)])
                    
                    # transcript_text = preprocess(transcript_text)

                    # metadata = {
                    #     "transcript_id": transcript_id,
                    #     "media_id": media_id
                    # }

                    # document = Document(
                    #     page_content=transcript_text, metadata=metadata)
                    
                    # logging.info(f"Reindexing Transcript ID: {transcript_id}")
                    
                    # vector_store.add_documents(
                    #     documents=[document], ids=[str(transcript_id)])

                    # results.append(
                    #     {"transcript_id": transcript_id, "action": "indexed"})
                    
                    continue

                logging.info(f"Indexing transcript {i + 1}/{len(transcriptions)}...")
                
                vector_store.delete(ids=[str(transcript_id)])
                
                transcript_text = preprocess(transcript_text)

                metadata = {
                    "transcript_id": transcript_id,
                    "media_id": media_id
                }

                document = Document(
                    page_content=transcript_text, metadata=metadata)
                vector_store.add_documents(
                    documents=[document], ids=[str(transcript_id)])

                results.append(
                    {"transcript_id": transcript_id, "action": "indexed"})

        # Post results back to Laravel
        payload = {
            "status": "completed",
            "TRANSCRIPT_URL_API_post_INDEX_KEY": "BC6EF364FF47FC6933717984F8513",
            "results": results
        }
        
        logging.info(f"Payload: {payload}")

        requests.post(config.LARAVEL_INDEX_CALLBACK_URL,
                      json=payload, timeout=30)
        logging.info(
            "Indexing/deletion results successfully posted to Laravel.")

    except Exception as e:
        logging.exception("Exception during indexing thread.")

        error_payload = {
            "status": "failed",
            "error": str(e)
        }

        try:
            requests.post(config.LARAVEL_INDEX_CALLBACK_URL,
                          json=error_payload, timeout=30)
            logging.info("Error report posted to Laravel.")
        except Exception as err_post:
            logging.error(
                f"Failed to post error report to Laravel: {err_post}")


@api_view(["POST"])
def index_media_transcription(request):
    """
    Fire-and-forget API to process indexing or deletion of transcriptions.
    """
    try:
        logging.info("Index media transcription API called.")
        
        data = request.data
        logging.info(f"Request Data: {data}")
        
        transcriptions = data.get("transcriptions", [])
        to_be_deleted = data.get("to_be_deleted", {})
        ids_to_delete = to_be_deleted.get("ids", []) if to_be_deleted else []

        # Start background thread
        thread = threading.Thread(
            target=process_indexing, args=(transcriptions, ids_to_delete))
        thread.start()

        return Response({"status": "accepted"}, status=status.HTTP_202_ACCEPTED)

    except Exception as e:
        logging.exception("Error in async indexing API.")
        return Response({"status": "failed", "message": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# @api_view(["POST"])
# def index_media_transcription(request):
#     """
#     API to manage indexing and deletion of fatwas in Pinecone vector store.
#     """
#     try:
#         logging.info("------------------ Fatwa indexing API called ------------------")

#         # Extract data from request
#         data = request.data
#         logging.info(f"Request data received: {data}")

#         transcriptions = data.get("transcriptions", [])  # Expecting a list of chunks (each as a dict)
#         to_be_deleted = data.get("to_be_deleted", {})
#         ids_to_delete = []

#         if not transcriptions and not to_be_deleted:
#             logging.warning("No Add or deletion request found in request.")
#             return Response({"success": False, "message": "Add Transciption or deletion request is required."},
#                             status=status.HTTP_400_BAD_REQUEST)

#         if to_be_deleted:
#             ids_to_delete = to_be_deleted.get("ids", [])

#         logging.info(f"Transcription to be deleted: {ids_to_delete}")

#         logging.info(f"Transcription data: {transcriptions}")

#         results = []

#         if ids_to_delete:
#             for i, id in enumerate(ids_to_delete):
#                 logging.info(f"Processing deletion request for transcripts {i + 1}/{len(ids_to_delete)}...")

#                 if not id:
#                     logging.error("Deletion failed: Missing ID in transcript.")
#                     return Response({"success": False, "message": "ID is required for deletion."},
#                                     status=status.HTTP_400_BAD_REQUEST)

#                 vector_store.delete(ids=[str(id)])
#                 logging.info(f"Transcript deleted successfully. ID: {id}")
#                 results.append({"id": id, "action": "deleted"})
#         else:
#             logging.info("No deletion requested. Proceeding with indexing...")

#         # print(transcriptions)
#         # return HttpResponse("Process stopped here")

#         if transcriptions:
#             for i, transcriptions_record in enumerate(transcriptions):
#                 logging.info(f"Processing transcript for indexing {i + 1}/{len(transcriptions)}...")

#                 # else:
#                 transcript_text = transcriptions_record.get("transcript")
#                 transcript_id = transcriptions_record.get("transcript_id")

#                 if not transcript_text:
#                     logging.warning(f"No transcript text found for ID: {transcript_id}. Skipping indexing.")
#                     continue

#                 if int(transcriptions_record.get("is_indexed")) == 1:
#                     logging.info(f"Transcript with ID: {transcript_id} is already indexed. Skipping.")
#                     continue

#                 logging.debug(f"Preprocessing transcript text for ID: {transcript_id}")
#                 transcript_text = preprocess(transcript_text)

#                 # validate metadata not null or empty or none
#                 if not transcriptions_record.get("media_id") or not transcriptions_record.get("transcript") or not transcriptions_record.get("transcript_id"):
#                     logging.error(f"Missing metadata for Trasncript with ID: {transcript_id}.")
#                     return Response({"success": False, "message": "Metadata fields are required."},
#                                     status=status.HTTP_400_BAD_REQUEST)

#                 metadata = {
#                     "transcript_id": transcript_id,
#                     "media_id": transcriptions_record.get("media_id")
#                 }
#                 document = Document(page_content=transcript_text, metadata=metadata)

#                 logging.info(f"Indexing Trasncript with ID: {transcript_id}")
#                 vector_store.add_documents(documents=[document], ids=[str(transcript_id)])
#                 logging.info(f"Trasncript indexed successfully. ID: {transcript_id}")
#                 results.append({"transcript_id": transcript_id, "action": "indexed"})
#         else:
#             logging.warning("No Trasncript found for indexing.")

#         logging.info("All Trasncripts processed successfully.")
#         return Response({"success": True, "results": results}, status=status.HTTP_200_OK)

#     except Exception as e:
#         logging.exception("Error occurred while processing the Trasncript indexing API.")
#         return Response({"success": False, "message": str(e)},
#                         status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# def upload_video(request):
#     context = {}

#     if request.method == "POST" and request.FILES.get("video"):
#         video = Video.objects.create(
#             video_file=request.FILES["video"],
#             title=request.FILES["video"].name  # use file name as title
#         )

#         print("Transcription triggered for:", video.video_file.path)

#         transcribe_video(video.video_file.path, video)

#         print("Transcription completed for:", video.video_file.path)

#         return redirect("video_search:upload_video")

#     video = Video.objects.last()
#     if video:
#         segments = TranscriptSegment.objects.filter(video=video).order_by('start')
#         context = {"video": video, "segments": segments}

#     return render(request, "upload.html", context)

# def transcribe_from_url(request):
#     if request.method == 'POST':
#         print("Received POST request")
#         form = VideoURLForm(request.POST)
#         if form.is_valid():
#             print("Form is valid")
#             url = form.cleaned_data['url']
#             print("Video URL:", url)

#             # Step 1: Try to download the video
#             try:
#                 print("Starting video download...")
#                 response = requests.get(url, stream=True, timeout=60)
#                 response.raise_for_status()
#                 print("Video download response received")

#                 tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
#                 print(f"Temporary file created at {tmp.name}")

#                 try:
#                     for chunk in response.iter_content(chunk_size=1024 * 1024):
#                         if chunk:
#                             tmp.write(chunk)
#                     tmp.close()
#                     print("Video written to temporary file")

#                     # Step 2: Transcribe video without saving segments
#                     print("Loading Whisper model...")
#                     model = whisper.load_model("large")
#                     print("Transcribing...")
#                     result = model.transcribe(tmp.name)
#                     print("Transcription completed")

#                     # Extract segments
#                     segments = result['segments']
#                     transcript_list = [seg['text'] for seg in segments]
#                     full_transcript = "\n".join(transcript_list)
#                     print("Transcript extracted")

#                 finally:
#                     if os.path.exists(tmp.name):
#                         os.remove(tmp.name)
#                         print(f"Temporary file {tmp.name} deleted")

#                 # Step 3: Send to OpenAI
#                 prompt = generate_prompt_openai_summary_transcript(full_transcript)
#                 summary_response = get_openai_response_summary_transcript(prompt)
#                 summary_json = json.loads(summary_response)
#                 summary_list = summary_json.get("summary", [])
#                 print("OpenAI summary generated")

#                 # Send everything to template
#                 return render(request, 'display_transcript.html', {
#                     'form': form,
#                     'segments': segments,               # for actual transcript table
#                     'summary_list': summary_list,       # for OpenAI summary table
#                     'video_url': url
#                 })

#             except Exception as e:
#                 print(f"Exception occurred: {e}")
#                 messages.error(request, f"Error: {e}")
#         else:
#             print("Form is invalid")
#     else:
#         print("GET request received")
#         form = VideoURLForm()

#     return render(request, 'upload_url.html', {'form': form})


# def view_transcript(request, video_id):
#     video = Video.objects.get(id=video_id)
#     return render(request, 'view_transcript.html', {'video': video})


# def clean_json_block(text):
#     match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL)
#     return match.group(1).strip() if match else text.strip()


# @api_view(['POST'])
# def transcribe_and_summarize(request):
#     logging.info("Received POST request for transcription and summarization.")

#     url = request.data.get('url')
#     logging.info(f"Video URL received: {url}")

#     if not url:
#         logging.error("URL is missing from request.")
#         return Response({'error': 'URL is required'}, status=status.HTTP_400_BAD_REQUEST)

#     try:
#         # Download the video
#         logging.info("Starting video download...")
#         response = requests.get(url, stream=True, timeout=60)
#         response.raise_for_status()
#         logging.info("Video download successful.")

#         tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
#         logging.info(f"Temporary file created: {tmp.name}")

#         for chunk in response.iter_content(chunk_size=1024 * 1024):
#             if chunk:
#                 tmp.write(chunk)
#         tmp.close()
#         logging.info("Video successfully written to temporary file.")

#         # Transcription with Whisper
#         logging.info("Loading Whisper model...")
#         model = whisper.load_model("large")
#         logging.info("Model loaded. Starting transcription...")
#         result = model.transcribe(tmp.name, language="urdu")
#         logging.info("Transcription complete.")

#         segments = result.get("segments", [])
#         original_transcript = [
#             {
#                 "start": round(seg["start"], 2),
#                 "end": round(seg["end"], 2),
#                 "text": seg["text"]
#             } for seg in segments
#         ]

#         # full_text = "\n".join(seg["text"] for seg in segments)
#         logging.info("Preparing prompt for OpenAI summarization.")

#         # Summarization
#         prompt = generate_prompt_openai_summary_transcript(original_transcript)
#         logging.info("Prompt generated. Requesting summary from OpenAI.")
#         summary_text = get_openai_response_summary_transcript(prompt)
#         logging.info("Summary response received from OpenAI.")
#         cleaned_summary = clean_json_block(summary_text)
#         logging.info(f"Summary response: {summary_text}")

#         try:
#             summary_json = json.loads(cleaned_summary)
#             summary = summary_json.get("summary", [])
#             logging.info("Summary parsed successfully.")
#         except Exception as e:
#             logging.error(f"Failed to parse summary JSON: {e}")
#             # logging.warning("Failed to parse summary JSON. Returning raw text.")
#             summary = [{"timestamp": "", "text": cleaned_summary.strip()}]

#         # Clean up
#         os.remove(tmp.name)
#         logging.info("Temporary file deleted.")

#         return Response({
#             "status": "success",
#             "original_transcript": original_transcript,
#             "summary": summary
#         })

#     except Exception as e:
#         logging.exception(f"An error occurred during transcription or summarization. -- {e}")
#         return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
