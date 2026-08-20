from django.urls import path
from . import views

app_name = 'home'

urlpatterns = [
    path('', views.splash_page, name='splash'),
]
