import tiktoken
from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()


encoding = tiktoken.encoding_for_model('gpt-4')

MODEL_GPT_41 = 'gpt-4.1'
MODEL_GPT_41_NANO = 'gpt-4.1-nano'
MODEL_GPT_41_MINI = 'gpt-4.1-mini'

MODEL_GPT_4O_MINI = 'gpt-4o-mini'
MODEL_GPT_4O = 'gpt-4o'

MODEL_GPT_4 = 'gpt-4'
MODEL_GPT_35_TURBO = 'gpt-3.5-turbo'

EMBEDDING_MODEL = 'text-embedding-3-large'


OPENAI_API_KEY_FATWA_SEARCH = os.getenv('OPENAI_API_KEY_FATWA_SEARCH')
OPENAI_CLIENT_FATWA_SEARCH = OpenAI(api_key=OPENAI_API_KEY_FATWA_SEARCH)
PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
FATWA_SEARCH_INDEX_NAME = os.getenv('FATWA_SEARCH_INDEX_NAME')
X_Auth_Signature = os.getenv('X_AUTH_SIGNATURE')


encoding = tiktoken.get_encoding("cl100k_base")
MIN_TOKENS = 300
MAX_TOKENS = 500
PRIMARY_SEPARATORS = ['\n', '\r\n', '\r', '\u2028', '\u2029']
SECONDARY_SEPARATORS = [',', '،', ':', ';', ')', ']', '﴾', '﴿', ',', '.', '۔', '؟', '-', '.',]


OPENAI_API_KEY_VIDEO_SEARCH = os.getenv('OPENAI_API_KEY_VIDEO_SEARCH')
OPENAI_CLIENT_VIDEO_SEARCH = OpenAI(api_key=OPENAI_API_KEY_VIDEO_SEARCH)
VIDEO_SEARCH_PINECONE_API_KEY = os.getenv('VIDEO_SEARCH_PINECONE_API_KEY')
VIDEO_SEARCH_INDEX_NAME = os.getenv('VIDEO_SERACH_INDEX_NAME')
TRANSCRIPT_POST_API_LARAVEL_URL = os.getenv('TRANSCRIPT_POST_API_LARAVEL_URL')
LARAVEL_INDEX_CALLBACK_URL = os.getenv('LARAVEL_INDEX_CALLBACK_URL')
LARAVEL_EMBED_CALLBACK_URL = os.getenv('LARAVEL_EMBED_CALLBACK_URL')

QDRANT_HOST=os.getenv('QDRANT_HOST')
QDRANT_PORT=os.getenv('QDRANT_PORT')
QDRANT_API_KEY=os.getenv('QDRANT_API_KEY')

QURAN_INDEX_NAME="quran_index_v2"
HADEES_INDEX_NAME="hadees_index_v1"
BOOK_SEARCH_INDEX_NAME="books_index_v1"

ELEVENLABS_API_KEY = os.getenv('ELEVENLABS_API_KEY')