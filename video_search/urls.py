from django.urls import path
from . import view_admin, view_client

app_name = 'video_search'

urlpatterns = [ 
    # path('', views.upload_video, name='upload_video'),
    # path('', views.transcribe_from_url, name='upload_url'),
    # path('transcript/<int:video_id>/', views.view_transcript, name='view_transcript'),
    path('api/transcribe/', view_admin.transcribe_and_summarize, name='api_transcribe'),
    path('api/index_transcription/', view_admin.index_media_transcription, name='api_index_transcription'),
    path('api/media_search/', view_client.media_search_api, name='api_media_search'),
    path('api/generate_embeddings/', view_admin.generate_embeddings, name='api_generate_embeddings'),

    # path('api/start-transcription/', views.start_transcription_task, name='start-transcription'),
    # path('api/task-status/<str:task_id>/', views.check_task_status, name='check-task-status'),
]
