from django.shortcuts import render, redirect
import tempfile
import requests
from django.contrib import messages
import os
import tempfile
from elevenlabs.client import ElevenLabs
import json
import re
import threading
from urllib.parse import urlparse
import datetime

from utils import preprocess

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

from qdrant_client import models, QdrantClient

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

embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY_VIDEO_SEARCH)
client = QdrantClient(host=config.QDRANT_HOST, api_key=config.QDRANT_API_KEY, port=config.QDRANT_PORT)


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


def build_transcript_segments(result):
    MAX_SEGMENT_DURATION = 60.0
    PAUSE_THRESHOLD = 1.5

    words = getattr(result, "words", None)
    if not words:
        return [{"start": 0, "end": 0, "text": getattr(result, "text", ""), "speaker": "speaker_0"}]

    segments = []
    seg_speaker = None
    seg_start = None
    seg_end = None
    seg_words = []
    prev_end = None

    def flush():
        if seg_words:
            segments.append({
                "start": round(seg_start, 2),
                "end": round(seg_end, 2),
                "text": " ".join(seg_words),
                "speaker": seg_speaker or "speaker_0"
            })

    for w in words:
        wtype    = getattr(w, "type", "word")
        wtext    = getattr(w, "text", "").strip()
        wstart   = getattr(w, "start", None)
        wend     = getattr(w, "end", None)
        wspeaker = getattr(w, "speaker_id", None)

        if wtype == "audio_event":
            flush()
            seg_speaker = seg_start = seg_end = None
            seg_words = []
            prev_end = None
            continue

        if wtype == "spacing" or not wtext:
            continue

        speaker_changed  = wspeaker != seg_speaker
        pause_too_long   = (
            prev_end is not None and wstart is not None
            and (wstart - prev_end) >= PAUSE_THRESHOLD
        )
        segment_too_long = (
            seg_start is not None and wstart is not None
            and (wstart - seg_start) >= MAX_SEGMENT_DURATION
        )

        if speaker_changed or pause_too_long or segment_too_long:
            flush()
            seg_speaker = wspeaker
            seg_start   = wstart
            seg_words   = []

        if seg_start is None:
            seg_start = wstart

        seg_end  = wend
        prev_end = wend
        seg_words.append(wtext)

    flush()
    return segments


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

        # Step 2: Transcribe using ElevenLabs Scribe v2
        try:
            elevenlabs_client = ElevenLabs(api_key=config.ELEVENLABS_API_KEY)
            with open(tmp.name, "rb") as audio_file:
                result = elevenlabs_client.speech_to_text.convert(
                    file=("video.mp4", audio_file, "video/mp4"),
                    model_id="scribe_v2",
                    language_code="ur",
                    diarize=True,
                    timestamps_granularity="word",
                    tag_audio_events=False,
                )
            original_transcript = build_transcript_segments(result)
        except Exception as elevenlabs_err:
            raise Exception(f"ElevenLabs transcription failed: {elevenlabs_err}")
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
        

@api_view(['POST'])
def generate_embeddings(request):
    """
    Fire-and-forget API to generate embeddings for transcriptions.
    """
    try:
        logging.info("Generate embeddings API called.")

        data = request.data
        logging.info(f"Request Data: {data}")
        
        transcripts = data.get("transcripts", [])

        # Start background thread
        thread = threading.Thread(target=process_embeddings, args=(transcripts,))
        thread.start()

        return Response({"status": "accepted"}, status=status.HTTP_202_ACCEPTED)

    except Exception as e:
        logging.exception("Error in async indexing API.")
        return Response({"status": "failed", "message": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


def process_embeddings(transcripts):
    try:
        results = []

        if not transcripts:
            return Response(
                {'status': 'error', 'message': 'No transcripts provided'},
                status=status.HTTP_400_BAD_REQUEST
            )

        for transcript in transcripts:
            if not isinstance(transcript, dict):
                continue

            transcript_id = transcript.get("id")
            text = transcript.get("transcript")

            if not transcript_id or not text:
                continue

            # Generate embeddings (take first element because it returns a list of vectors)
            vectors = embeddings.embed_documents([text])[0]

            results.append({
                "id": transcript_id,
                "vector": vectors
            })
            
        # Post results back to Laravel
        payload = {
            "status": "completed",
            "TRANSCRIPT_URL_API_post_INDEX_KEY": "BC6EF364FF47FC6933717984F8513",
            "results": results
        }
        
        logging.info(f"Payload: {payload}")

        requests.post(config.LARAVEL_EMBED_CALLBACK_URL,
                      json=payload, timeout=30)
        logging.info("Embeddings successfully posted to Laravel.")

    except Exception as e:
        logging.exception("Exception during embedding thread.")
    
        error_payload = {
            "status": "failed",
            "error": str(e)
        }

        try:
            requests.post(config.LARAVEL_EMBED_CALLBACK_URL, json=error_payload, timeout=30)
            logging.info("Error report posted to Laravel.")
        except Exception as err_post:
            logging.error(
                f"Failed to post error report to Laravel: {err_post}")


def process_indexing(transcriptions, ids_to_delete):
    results = []

    try:
        if ids_to_delete:
            for i, id in enumerate(ids_to_delete):
                logging.info(
                    f"Deleting transcript {i + 1}/{len(ids_to_delete)}...")
                if id:
                    client.delete(collection_name=config.VIDEO_SEARCH_INDEX_NAME, points_selector=models.PointIdsList(points=[int(id)]))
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
                    client.delete(collection_name=config.VIDEO_SEARCH_INDEX_NAME, points_selector=models.PointIdsList(points=[int(transcript_id)]))

                logging.info(f"Indexing transcript {i + 1}/{len(transcriptions)}...")
                                
                transcript_text = preprocess(transcript_text)

                metadata = {
                    "transcript_id": transcript_id,
                    "media_id": media_id
                }

                payload_data = {
                    'page_content': transcript_text,
                    'metadata': metadata
                }
                
                vectors = embeddings.embed_documents(transcript_text)
                
                point = models.PointStruct(
                    id=int(transcript_id),
                    vector=vectors[0],
                    payload=payload_data
                )

                client.upsert(collection_name=config.VIDEO_SEARCH_INDEX_NAME, points=[point])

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
