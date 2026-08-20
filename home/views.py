from django.shortcuts import render

def splash_page(request):
    return render(request, 'home.html')
