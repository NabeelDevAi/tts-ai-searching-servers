from django.urls import path
# from . import views
from . import views_client_api
from . import views_admin_api

app_name = 'fatwa_search'

urlpatterns = [
    # path('fatwa-search/', views.pinecone_search_view, name='fatwa_search'),
    # path('fatwa-search/', views.pinecone_search_view, name='fatwa_search'),
    # path('fatwa-search', views.view_search, name='view_search'),
    # path('search/', views.view_search_pine, name='search_pine'),
    # path('fatwa-chunks/', views.fatwa_chunks_list, name='fatwa-chunks-list'),
    
    # path('api/fatwa-search/', views.fatwa_search_api, name='fatwa_search_api'),
    path('api/fatwa-search/', views_client_api.fatwa_search_api, name='fatwa_search_api'),
    path('api/load-more/', views_client_api.load_more, name='load_more'),
    path('api/fatwa-search-v2/', views_client_api.fatwa_search_api_v2, name='fatwa_search_api_v2'),
    path('api/fatwa-chunks/', views_admin_api.create_fatwa_chunks_api, name='create_fatwa_chunks_api'),
    path('api/index-fatwa/', views_admin_api.index_fatwa_api, name='index_fatwa_api'),
]
