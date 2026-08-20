from django.urls import path
from . import views_client_api

app_name = 'quran'

urlpatterns = [
    path('api/quran-search/', views_client_api.search_api, name='search_api'),
    path('api/load-more/', views_client_api.load_more, name='load_more'),
]
