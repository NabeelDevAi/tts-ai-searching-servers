from django.conf import settings
from django.conf.urls.static import static
from django.urls import path
from . import views

urlpatterns = [
    path('', views.tts_page, name='tts_home'),
    # path('pyttsx3/', views.text_to_speech, name='text_to_speech'),
    # path('edge-tts/', views.edge_tts_speak_api, name='edge_tts_speak'),
    path('api/tts/', views.edge_tts_speak_api, name='tts'),
    path('convert-tts/', views.convert_tts, name='convert_tts'),
]


if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)