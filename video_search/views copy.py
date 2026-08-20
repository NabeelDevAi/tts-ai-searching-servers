# from django.shortcuts import render, redirect
# # from .models import Video, TranscriptSegment
# # from .whisper_utils import transcribe_video
# import tempfile
# import requests
# from django.contrib import messages
# # from .forms import VideoURLForm
# # from .models import Video
# import os
# import tempfile
# import whisper
# import json

# # from utils import get_openai_response, generate_prompt_openai

# from rest_framework.decorators import api_view
# from rest_framework.response import Response
# from rest_framework import status

# import threading
# import uuid

# import time
# from datetime import datetime

# def log_step(task_id, step_name, status, start_time=None):
#     entry = {
#         'step': step_name,
#         'status': status,
#         'timestamp': datetime.now().isoformat()
#     }
#     if status == 'completed' and start_time:
#         entry['duration'] = round(time.time() - start_time, 2)
#     TASKS[task_id]['steps'].append(entry)


# # In-memory store (Use Redis or DB for production)
# TASKS = {}

# import logging

# logging.basicConfig(
#     filename='app.log',
#     filemode='a',
#     level=logging.INFO,
#     format='%(message)s',
#     encoding='utf-8'
# )
                
# # def upload_video(request):
# #     context = {}
    
# #     if request.method == "POST" and request.FILES.get("video"):
# #         video = Video.objects.create(
# #             video_file=request.FILES["video"],
# #             title=request.FILES["video"].name  # use file name as title
# #         )
        
# #         print("Transcription triggered for:", video.video_file.path)
        
# #         transcribe_video(video.video_file.path, video)
        
# #         print("Transcription completed for:", video.video_file.path)

# #         return redirect("video_search:upload_video")

# #     video = Video.objects.last()
# #     if video:
# #         segments = TranscriptSegment.objects.filter(video=video).order_by('start')
# #         context = {"video": video, "segments": segments}
    
# #     return render(request, "upload.html", context)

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
#                 prompt = generate_prompt_openai(full_transcript)
#                 summary_response = get_openai_response(prompt)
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
#         result = model.transcribe(tmp.name)
#         logging.info("Transcription complete.")

#         segments = result.get("segments", [])
#         original_transcript = [
#             {
#                 "start": round(seg["start"], 2),
#                 "end": round(seg["end"], 2),
#                 "text": seg["text"]
#             } for seg in segments
#         ]

#         full_text = "\n".join(seg["text"] for seg in segments)
#         logging.info("Preparing prompt for OpenAI summarization.")

#         # Summarization
#         prompt = generate_prompt_openai(full_text)
#         logging.info("Prompt generated. Requesting summary from OpenAI.")
#         summary_text = get_openai_response(prompt)
#         logging.info("Summary response received from OpenAI.")

#         try:
#             summary_json = json.loads(summary_text)
#             summary = summary_json.get("summary", [])
#             logging.info("Summary parsed successfully.")
#         except json.JSONDecodeError:
#             logging.warning("Failed to parse summary JSON. Returning raw text.")
#             summary = [{"timestamp": "", "text": summary_text.strip()}]

#         # Clean up
#         os.remove(tmp.name)
#         logging.info("Temporary file deleted.")

#         return Response({
#             "status": "success",
#             "original_transcript": original_transcript,
#             "summary": summary
#         })

#     except Exception as e:
#         logging.exception("An error occurred during transcription or summarization.")
#         return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)    
    

# def process_video_task(task_id, url):
#     try:
#         TASKS[task_id]['status'] = 'processing'
#         TASKS[task_id]['steps'] = []

#         # --- Download Step ---
#         TASKS[task_id]['progress'] = 'Downloading video...'
#         start_time = time.time()
#         log_step(task_id, 'Downloading video', 'started')

#         response = requests.get(url, stream=True, timeout=60)
#         response.raise_for_status()
#         tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
#         for chunk in response.iter_content(chunk_size=1024 * 1024):
#             if chunk:
#                 tmp.write(chunk)
#         tmp.close()

#         log_step(task_id, 'Downloading video', 'completed', start_time)

#         # --- Transcription Step ---
#         TASKS[task_id]['progress'] = 'Transcribing audio...'
#         start_time = time.time()
#         log_step(task_id, 'Transcribing audio', 'started')

#         model = whisper.load_model("large")
#         result = model.transcribe(tmp.name)

#         log_step(task_id, 'Transcribing audio', 'completed', start_time)

#         segments = result.get("segments", [])
#         original_transcript = [
#             {
#                 "start": round(seg["start"], 2),
#                 "end": round(seg["end"], 2),
#                 "text": seg["text"]
#             } for seg in segments
#         ]

#         full_text = "\n".join(seg["text"] for seg in segments)

#         # --- Summarization Step ---
#         TASKS[task_id]['progress'] = 'Summarizing content...'
#         start_time = time.time()
#         log_step(task_id, 'Summarizing content', 'started')

#         prompt = generate_prompt_openai(full_text)
#         summary_text = get_openai_response(prompt)

#         try:
#             summary_json = json.loads(summary_text)
#             summary = summary_json.get("summary", [])
#         except json.JSONDecodeError:
#             summary = [{"timestamp": "", "text": summary_text.strip()}]

#         log_step(task_id, 'Summarizing content', 'completed', start_time)

#         os.remove(tmp.name)

#         # --- Completion ---
#         TASKS[task_id]['status'] = 'completed'
#         TASKS[task_id]['progress'] = 'Done'
#         TASKS[task_id]['result'] = {
#             'original_transcript': original_transcript,
#             'summary': summary
#         }

#     except Exception as e:
#         TASKS[task_id]['status'] = 'failed'
#         TASKS[task_id]['progress'] = 'Error'
#         TASKS[task_id]['error'] = str(e)
#         log_step(task_id, 'Processing failed', 'error')

    
# @api_view(['POST'])
# def start_transcription_task(request):
#     url = request.data.get('url')
#     if not url:
#         return Response({'error': 'URL is required'}, status=400)

#     task_id = str(uuid.uuid4())
#     TASKS[task_id] = {'status': 'queued', 'progress': 'Waiting to start...', 'result': None, 'error': None}

#     # Start background processing
#     threading.Thread(target=process_video_task, args=(task_id, url)).start()

#     return Response({'task_id': task_id})


# @api_view(['GET'])
# def check_task_status(request, task_id):
#     task = TASKS.get(task_id)
#     if not task:
#         return Response({'error': 'Invalid task ID'}, status=404)

#     response = {
#         'status': task['status'],
#         'progress': task['progress'],
#         'steps': task.get('steps', [])
#     }

#     if task['status'] == 'completed':
#         response['result'] = task['result']
#     elif task['status'] == 'failed':
#         response['error'] = task['error']

#     return Response(response)
