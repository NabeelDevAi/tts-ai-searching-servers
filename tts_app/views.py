import os
# import pyttsx3
import asyncio
import edge_tts
import random
import string
from datetime import datetime
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from django.shortcuts import render
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status

def tts_page(request):
    return render(request, 'tts.html')


# Function to generate a random string of letters and digits
def generate_random_string(length=8):
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))

# Function to generate the unique filename combining date-time and random string
def generate_unique_filename():
    # Get the current time in a specific format (YYYY-MM-DD_HH-MM-SS)
    now = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    
    # Generate a random string (e.g., 8 characters long)
    random_str = generate_random_string()
    
    # Combine both (timestamp + random string) for a unique filename
    filename = f"output_{now}_{random_str}.mp3"
    
    return filename

# @csrf_exempt  # Disable CSRF for testing purposes (for production, handle properly)
# def text_to_speech(request):
#     if request.method == 'POST':
#         text = request.POST.get('text')
#         if not text:
#             return JsonResponse({'error': 'Missing "text" parameter'}, status=400)

#         engine = pyttsx3.init()
#         engine.setProperty('rate', 175)

#         voices = engine.getProperty('voices')
#         for voice in voices:
#             if 'male' in voice.name.lower():
#                 engine.setProperty('voice', voice.id)
#                 break

#         output_file = "output.mp3"
#         engine.save_to_file(text, output_file)
#         engine.runAndWait()

#         with open(output_file, 'rb') as f:
#             audio_data = f.read()

#         os.remove(output_file)

#         response = HttpResponse(audio_data, content_type='audio/mpeg')
#         response['Content-Disposition'] = 'attachment; filename="output.mp3"'
#         return response

#     return JsonResponse({'message': 'POST request bhejo with "text" parameter'}, status=200)


# 🔹 Function 2: Edge TTS (Microsoft Neural)
# @csrf_exempt
# def edge_tts_speak(request):
#     if request.method == 'POST':
        
#         text = request.POST.get('text')
#         language = request.POST.get('language')

#         if not text:
#             return JsonResponse({'error': 'Missing "text" parameter'}, status=400)

#         print(language)
#         if language == 'ur':
#             voice = "ur-PK-AsadNeural"
#         else:
#             voice = "en-GB-RyanNeural"
       
#         rate = "-2%"

#         #text = """<speak version="1.0" xml:lang="ur-PK">جامعۃ المدینہ <break time="300ms"/> (پاکستان و انٹرنیشنل) <break time="300ms"/> کا نیا تعلیمی سال 2025ء <break time="300ms"/> 12 اپریل سے شروع ہوگا۔ <break time="500ms"/>جس میں دورہ حدیث کے طلباء کے لیے <break time="200ms"/> صحیح البخاری کا افتتاحی درس ہوگا۔ <break time="600ms"/>اس معتبر مجموعہ حدیث کی پہلی حدیث شریف <break time="300ms"/> داعی اسلام، احیائے سنت، عالمی شہرت یافتہ اسلامی اسکالر، <break time="400ms"/> لاکھوں عقیدت مندوں کے روحانی مرشد، سنتوں کے پیکر، <break time="400ms"/> علم و تقویٰ کے مجسمہ، <break time="300ms"/> شیخ طریقت، امیر اہل سنت حضرت علامہ مولانا محمد الیاس عطار قادری دامت برکاتہم العالیہ <break time="300ms"/> پڑھائیں گے۔</speak>"""

#         async def generate_audio():
#             tts = edge_tts.Communicate(text=text, voice=voice, rate=rate)
#             await tts.save("output_edge.mp3")

#         asyncio.run(generate_audio())

#         with open("output_edge.mp3", "rb") as f:
#             audio_data = f.read()

#         os.remove("output_edge.mp3")

#         response = HttpResponse(audio_data, content_type='audio/mpeg')
#         response['Content-Disposition'] = 'attachment; filename="output_edge.mp3"'
#         return response

#     return JsonResponse({'message': 'POST request bhejo with "text" parameter for Edge TTS'}, status=200)


@api_view(["POST"])
def edge_tts_speak_api(request):
    text = request.data.get('text')
    language = request.data.get('language', 'en')  # default to 'en' if not provided

    if not text:
        return Response({'error': 'Missing "text" parameter'}, status=status.HTTP_400_BAD_REQUEST)

    if language == 'ur':
        voice = "ur-PK-AsadNeural"
    else:
        voice = "en-GB-RyanNeural"

    rate = "-2%"

    async def generate_audio():
        tts = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        await tts.save("output_edge.mp3")

    try:
        asyncio.run(generate_audio())
        with open("output_edge.mp3", "rb") as f:
            audio_data = f.read()
        os.remove("output_edge.mp3")
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    response = HttpResponse(audio_data, content_type='audio/mpeg')
    response['Content-Disposition'] = 'attachment; filename="output_edge.mp3"'
    return response


def convert_tts(request):
    if request.method == 'POST':
        text = request.POST.get('text')
        language = request.POST.get('language')

        if not text:
            return JsonResponse({'error': 'Missing "text" parameter'}, status=400)

        try:
            if language == 'ur':
                voice = "ur-PK-AsadNeural"
            else:
                voice = "en-GB-RyanNeural"
                
            rate = "-2%"
            file_name = generate_unique_filename()
            file_path = os.path.join(settings.MEDIA_ROOT, file_name)

            # ssml_text = '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="ur-PK">صرف ایک ٹیسٹ</speak>'


            async def generate_audio():
                try:
                    tts = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                    await tts.save(file_path)
                    print("Audio file saved at:", file_path)
                except Exception as async_error:
                    print("Async error:", async_error)
                    raise

            asyncio.run(generate_audio())

            if not os.path.exists(file_path):
                print("File not created:", file_path)
                return JsonResponse({'error': 'Audio file was not generated'}, status=500)
            else:
                print("File created:", file_path)

            with open(file_path, "rb") as f:
                audio_data = f.read()

           # os.remove(file_path)

            file_url = f"{settings.MEDIA_URL}{file_name}" 
            return JsonResponse({
                'success': True,
                'file_url': file_url
            })
        except Exception as e:
            print("Error during generate_audio:", e)
            return JsonResponse({'error': str(e)}, status=500)