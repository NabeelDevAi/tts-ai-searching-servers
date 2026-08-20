import logging
import config
import ast
import os
import re
import string
from urduhack import normalize
from django.conf import settings

logging.basicConfig(
    filename='app.log',
    filemode='a',
    level=logging.INFO,
    format='%(message)s',
    encoding='utf-8'
)

## -------------------- Preprocessing Data Utils Starts -------------------- ##


def load_stopwords(file_name):
    file_path = os.path.join(settings.BASE_DIR, 'static', file_name)
    with open(file_path, 'r', encoding='utf-8') as file:
        stopwords = [line.strip() for line in file.readlines()]
    return stopwords


def load_prefixes(file_name):
    file_path = os.path.join(settings.BASE_DIR, 'static', file_name)
    with open(file_path, 'r', encoding='utf-8') as file:
        prefixes = [line.strip() for line in file.readlines()]
    return prefixes


def load_suffixes(file_name):
    file_path = os.path.join(settings.BASE_DIR, 'static', file_name)
    with open(file_path, 'r', encoding='utf-8') as file:
        suffixes = [line.strip() for line in file.readlines()]
    return suffixes


def load_punctuation(file_name):
    file_path = os.path.join(settings.BASE_DIR, 'static', file_name)
    with open(file_path, 'r', encoding='utf-8') as file:
        punctuation = [line.strip() for line in file.readlines()]
    return ''.join(punctuation)


stopwords = load_stopwords('stop_words.txt')
prefixes = load_prefixes('prefixes.txt')
suffixes = load_suffixes('suffixes.txt')
urdu_punctuation = load_punctuation('punctuation.txt')


def simple_stem(word):
    for suffix in suffixes:
        if word.endswith(suffix):
            word = word[:-len(suffix)]

    for prefix in prefixes:
        if word.startswith(prefix):
            word = word[len(prefix):]

    return word


def preprocess(data):
    try:
        normalized_text = normalize(data)
        normalized_text = re.sub(
            r'[\u0650-\u0652\u0617-\u061A]', '', normalized_text)
        cleaned_text = re.sub(
            f"[{re.escape(string.punctuation + urdu_punctuation)}]", "", normalized_text)
        cleaned_text = re.sub(r'[\d۰-۹]', '', cleaned_text)
        cleaned_text = cleaned_text.lower()
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()

        return cleaned_text
    except Exception as e:
        print(f"Error preprocessing data: {e}")
        return ""


## -------------------- Preprocessing Data Utils Ends -------------------- ##

def calculate_tokens(text):
    """
    Calculate the number of tokens in a given text.
    """
    tokens = config.encoding.encode(text)
    logging.info(f"Token count: {len(tokens)}")
    return len(tokens)


def generate_prompt_openai_summary_transcript(transcription):
    """
    Generate the prompt for OpenAI to summarize the transcription along with its time stamps.
    The response should be in a specific JSON format.
    """

    prompt = f"""
        You are an AI assistant. Your task is to read the following transcription and return a summarized version with important **distinct** points and their corresponding timestamps.
        
        ✅ Focus only on **meaningful topic changes or shifts in argument or perspective**.
        ✅ Group similar lines or thoughts under one summary point.
        ✅ Avoid repetition or making one point multiple times in different words.
        ✅ Summarize naturally and clearly in the **original language of the transcription**, without translating it.
        ✅ Use the timestamp from the **start of each new topic**, not necessarily every sentence.
        
        Format the output strictly as this JSON array:
        
        {{
        "summary": [
            {{"timestamp": "0.0s", "text": "پہلا اہم نکتہ"}},
            {{"timestamp": "10.64s", "text": "دوسرا نکتہ"}},
            ...
        ]
        }}
        
        Transcription:
        {transcription}
    """

    total_tokens = calculate_tokens(prompt)
    logging.info(f"Total tokens in the prompt: {total_tokens}")

    return prompt


def get_openai_response_summary_transcript(prompt):
    """
    Call the OpenAI API to get a response based on the provided prompt.
    """
    logging.info("OpenAI API call to generate response...")
    logging.info(f"Tokens of Prompt: {calculate_tokens(prompt)}")
    logging.info(f"Prompt: {prompt}")
    try:
        response = config.OPENAI_CLIENT_VIDEO_SEARCH.chat.completions.create(
            model=config.MODEL_GPT_4O,
            messages=[
                {
                    "role": "system",
                    "content": ("You are an AI assistant. Your task is to read the following transcription and return a summarized version with important points and their corresponding timestamps. ")
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        final_response = response.choices[0].message.content
        return final_response.strip()

    except Exception as e:
        logging.error(f"Error calling OpenAI API: {e}")
        return "Something went wrong. Please try again later."


def filter_fatwa_results_openai_prompt(documents, query):
    document_texts = "\n\n".join(
        [f"[{i}] Text: {doc.get('text', '')}" for i,
         doc in enumerate(documents)]
    )
 
    prompt = f"""
    You are an expert Islamic assistant specializing in filtering fatwa documents based on their relevance to a user's Islamic query.
 
    User Query:
    \"\"\"{query}\"\"\"
 
    Your task:
    - Read the query carefully.
    - Review the fatwa documents and find only those that explicitly and clearly answer the user’s query.
    - Do NOT include documents that are vague, partially related, or require interpretation.
    - Do NOT generate or summarize fatwas on your own.
    - If none of the fatwas are relevant, return an empty list.
 
    Output Format:
    Return only the IDs (like [1,2], etc.) of the most relevant documents, as a Python list of integers.
    If relevant documents are [1], [3], then your answer should be: [1, 3]
    if there is no relevant document then your answer should be: []
   
    Below are fatwa documents with their respective IDs and text:
    {document_texts}
    """
 
    # Log the prompt tokens
    tokens = calculate_tokens(prompt)
    logging.info(f"Total Tokens for this Prompt - {tokens}")
 
    return prompt
 
 
def filter_fatwa_results_openai(prompt):
    """
    Filter the results using OpenAI API based on the provided query.
    Create a prompt to ask the model to filter the results based on the query and only include relevant content.
    """
 
    logging.info("OpenAI API call to filter results...")
    # logging.info(f"prompt: {prompt}")
 
    response = config.OPENAI_CLIENT_FATWA_SEARCH.chat.completions.create(
        model=config.MODEL_GPT_41_MINI,
        messages=[
            {
                "role": "system",
                "content": """
                    You are a trusted Islamic assistant tasked with filtering fatwa documents. Your role is to analyze a user’s query and select only those fatwa documents that directly and explicitly address the query.
 
                    Do not generate fatwas yourself. Do not assume or infer beyond the given fatwa texts. Do not include documents based on partial or vague similarity.
 
                    Only select fatwas that clearly and directly answer the question from within their content.
 
                    If none of the documents sufficiently address the query, return an empty result.
                """
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.0
    )
 
    logging.info(f"OpenAI Response: {response.choices[0].message.content}")
 
    response_token = calculate_tokens(response.choices[0].message.content)
 
    filtered_ids_str = response.choices[0].message.content.strip()
 
    try:
        filtered_ids = ast.literal_eval(filtered_ids_str)
        if not isinstance(filtered_ids, list):
            raise ValueError("Expected a list of integers.")
        return [int(i) for i in filtered_ids], response_token
    except Exception as e:
        logging.error(f"Failed to parse filtered IDs: {e}")
        return []
 
 
def filter_prompt(documents, query):
    document_texts = "\n\n".join(
        [f"[{i}] Text: {doc.get('text', '')}" for i,
         doc in enumerate(documents)]
    )
 
    prompt = f"""
    You are an expert Islamic assistant specializing in filtering islamic documents based on their relevance to a user's Islamic query.
 
    User Query:
    \"\"\"{query}\"\"\"
 
    Your task:
    - Read the query carefully.
    - Review all the documents and find only those that explicitly and clearly answer the user’s query.
    - Do NOT include documents that are vague, partially related, or require interpretation.
    - Do NOT generate or summarize data on your own.
    - If none of the documents are relevant, return an empty list.
 
    Output Format:
    Return only the IDs (like [1,2], etc.) of the most relevant documents, as a Python list of integers.
    If relevant documents are [1], [3], then your answer should be: [1, 3]
    if there is no relevant document then your answer should be: []
   
    Below are the documents with their respective IDs and text:
    {document_texts}
    """
 
    # Log the prompt tokens
    tokens = calculate_tokens(prompt)
    logging.info(f"Total Tokens for this Prompt - {tokens}")
 
    return prompt
 
 
def filter_results(prompt):
    """
    Filter the results using OpenAI API based on the provided query.
    Create a prompt to ask the model to filter the results based on the query and only include relevant content.
    """
 
    logging.info("OpenAI API call to filter results...")
    # logging.info(f"prompt: {prompt}")
 
    response = config.OPENAI_CLIENT_FATWA_SEARCH.chat.completions.create(
        
        model=config.MODEL_GPT_41_MINI,
        messages=[
            {
                "role": "system",
                "content": """
                    You are a trusted Islamic assistant tasked with filtering islamic documents. Your role is to analyze a user’s query and select only those documents that directly and explicitly address the query.
 
                    Do not generate. Do not assume or infer beyond the given texts. Do not include documents based on partial or vague similarity.
 
                    Only select documents that clearly and directly answer the question from within their content.
 
                    If none of the documents sufficiently address the query, return an empty result.
                """
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.0
    )
 
    logging.info(f"OpenAI Response: {response.choices[0].message.content}")
 
    response_token = calculate_tokens(response.choices[0].message.content)
 
    filtered_ids_str = response.choices[0].message.content.strip()
 
    try:
        filtered_ids = ast.literal_eval(filtered_ids_str)
        if not isinstance(filtered_ids, list):
            raise ValueError("Expected a list of integers.")
        return [int(i) for i in filtered_ids], response_token
    except Exception as e:
        logging.error(f"Failed to parse filtered IDs: {e}")
        return []
 

def get_simplify_semantic_queries(query):
    prompt = f"""
        You are an expert prompt engineer and semantic query generator. Your task is to take a user’s query and generate 4 to 5 simplified, semantically rich alternative queries that can be used for semantic search or retrieval purposes.

        The simplified queries should:
        - Be short and to the point.
        - Use synonyms or equivalent Islamic terms where appropriate.
        - Preserve the original intent.
        - Avoid unnecessary helper words.
        - Be phrased like independent questions.
        - Do not generate duplicate queries or queries that are too similar to each other.
        - Ensure the queries are in the same language as the user's original query.
        - Generate synonymous queries that are semantically similar to the original query.

        Here is the user's original query:
        "{query}"

        Return 5 semantically rich and synonymous queries in a python list format.
    """

    try:
        response = config.OPENAI_CLIENT_FATWA_SEARCH.chat.completions.create(
            model=config.MODEL_GPT_4O_MINI,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert prompt engineer and semantic query generator. Your task is to take a user’s query and generate 4 to 5 simplified, semantically rich alternative queries that can be used for semantic search or retrieval purposes."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.8
        )
        simplified_query = response.choices[0].message.content.strip()
        return simplified_query
    except Exception as e:
        logging.error(f"Error generating simplified query: {e}")
        return query


# def search_elastic_di_fatwa(vector_input, index, size):
#     """
#     Perform a vector search on Elasticsearch and return the paginated results.
#     Returns id, title, and pdf_url from the search results.
#     """
#     try:
#         results = config.es.search(
#             index=index,
#             body={
#                 "size": size,
#                 "query": {
#                     "bool": {
#                         "must": [
#                             {
#                                 "script_score": {
#                                     "query": {
#                                         "match_all": {}
#                                     },
#                                     "script": {
#                                         "source": "cosineSimilarity(params.query_vector, 'vectors') + 1.0",
#                                         "params": {
#                                             "query_vector": vector_input
#                                         }
#                                     }
#                                 }
#                             }
#                         ]
#                     }
#                 }
#             }
#         )
#     except Exception as e:
#         logging.error(f"Error occurred while searching: {str(e)}")
#         return []

#     search_results = []
#     for hit in results["hits"]["hits"]:
#         fatwa_id = hit["_source"].get("fatwa_id", "")
#         title = hit["_source"].get("title", "")
#         question = hit["_source"].get("question", "")
#         answer = hit["_source"].get("answer", "")
#         pdf_url = hit["_source"].get("pdf_url", "")
#         score = hit["_score"]

#         search_results.append({
#             "fatwa_id": fatwa_id,
#             "title": title,
#             "question": question,
#             "answer": answer,
#             "pdf_url": pdf_url,
#             "score": score
#         })

#     return search_results


# def search_elastic_fatwa_search(vector_input, index):
#     try:
#         results = config.es.search(
#             index=index,
#             body={
#                 "size": 20,  # Limit to 20 results
#                 "query": {
#                     "script_score": {
#                         "query": {
#                             "match_all": {}
#                         },
#                         "script": {
#                             "source": "cosineSimilarity(params.query_vector, 'vectors') + 1.0",
#                             "params": {
#                                 "query_vector": vector_input
#                             }
#                         }
#                     }
#                 }
#             }
#         )
#     except Exception as e:
#         logging.error(f"Error occurred while searching: {str(e)}")
#         return []

#     search_results = []
#     for hit in results["hits"]["hits"]:
#         doc_id = hit["_id"]
#         fatwa_id = hit["_source"].get("fatwa_id", "")
#         title = hit["_source"].get("title", "")
#         question = hit["_source"].get("question", "")
#         answer = hit["_source"].get("answer", "")
#         pdf_url = hit["_source"].get("pdf_url", "")
#         score = hit["_score"]

#         search_results.append({
#             "id": doc_id,
#             "fatwa_id": fatwa_id,
#             "title": title,
#             "question": question,
#             "answer": answer,
#             "pdf_url": pdf_url,
#             "score": score
#         })

#     return search_results


# def search_elastic_fatwa_search(vector_input, index, start=0):
#     try:
#         results = config.es.search(
#             index=index,
#             body={
#                 "size": start+11,  # Fetch only 10 results at a time for pagination
#                 "from": start,
#                 "query": {
#                     "script_score": {
#                         "query": {
#                             "match_all": {}
#                         },
#                         "script": {
#                             "source": "cosineSimilarity(params.query_vector, 'vectors') + 1.0",
#                             "params": {
#                                 "query_vector": vector_input
#                             }
#                         }
#                     }
#                 }
#             }
#         )
#     except Exception as e:
#         logging.error(f"Error occurred while searching: {str(e)}")
#         return []

#     search_results = []
#     for hit in results["hits"]["hits"]:
#         doc_id = hit["_id"]
#         fatwa_id = hit["_source"].get("fatwa_id", "")
#         title = hit["_source"].get("title", "")
#         question = hit["_source"].get("question", "")
#         answer = hit["_source"].get("answer", "")
#         pdf_url = hit["_source"].get("pdf_url", "")
#         score = hit["_score"]

#         search_results.append({
#             "id": doc_id,
#             "fatwa_id": fatwa_id,
#             "title": title,
#             "question": question,
#             "answer": answer,
#             "pdf_url": pdf_url,
#             "score": score
#         })

#     return search_results

# def generate_vectors(preprocessed_text):
#     try:
#         return config.model.encode(preprocessed_text).tolist()
#     except Exception as e:
#         logging.error(f"Vector generation error: {str(e)}")
#         raise  # Re-raise the exception for handling in the calling function

def generate_vectors_openai(preprocessed_text):
    try:
        response = config.OPENAI_CLIENT_FATWA_SEARCH.embeddings.create(
            input=preprocessed_text,
            model=config.EMBEDDING_MODEL
        )
        return response.data[0].embedding
    except Exception as e:
        logging.error(f"Vector generation error: {str(e)}")
        raise  # Re-raise the exception for handling in the calling function


def refine_user_search_query(query,lang):
    """
    Refine the user search query using LLM.
    """
 
    prompt = f"""
        You are an AI Assistant. Your job is to refine the user's search query for most accurate semantic embedding intent and contextual search.
        Your task is to extract the actual question from the user input and rewrite it as a short, clear, and general question suitable for semantic and contextual search.
                       
        Here are the rules to follow for refining the query:
        - Remove all user persona and personal names like زید، علی، احمد etc.
        - Ignore all professions, personal background, and storytelling.
        - Focus only on the actual Islamic ruling being asked.
        - Output must be only one complete sentence.
        - Never use personal names or scenarios in the output.
       
        Language rules:
        - Convert user query into {lang} language, regardless of the input language while keeping the meaning intact.        
       
        Only return the cleaned, general Islamic question.
        Do not explain anything.
       
        user query: {query}
    """

    # Call the OpenAI API to get the refined query
    response = config.OPENAI_CLIENT_FATWA_SEARCH.chat.completions.create(
        model=config.MODEL_GPT_41_NANO,
        messages=[
            {
                "role": "system",
                "content": "You are an expert ai assistant who refines user queries for semantic search. Ensure the refined query is specific, contextually clear and complete."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.0
    )
    refined_query = response.choices[0].message.content.strip()
   
    refined_query_prompt_token = calculate_tokens(prompt)
    query_token = calculate_tokens(refined_query)
    response_token = calculate_tokens(response.choices[0].message.content)
 
    return refined_query, query_token, response_token, refined_query_prompt_token



def is_garbage(chunk: str) -> bool:
    chunk = chunk.strip().replace("\u200c", "")  # remove zero-width non-joiners

    garbage_pattern = re.compile(
        r'^\s*تاریخ\s*[:：]?\s*اجراء\s*[:：]?\s*'
        r'[0-9۰-۹]{1,2}\s*[^\d۰-۹/]{1,15}\s*[0-9۰-۹]{3,4}\s*ھ?\s*/\s*'
        r'[0-9۰-۹]{1,2}\s*[^\d۰-۹/]{1,15}\s*[0-9۰-۹]{3,4}\s*ء?\s*$'
    )
    
    url_only_pattern = re.compile(
        r"^\s*[\(\[\{«\"']*\s*(?:\(?\d+\)?\s*)?(?:https?://|www\.)[^\s<>\"']+[^\s<>\"'\)\]]\s*[\)\]\}»\"']*\s*$",
        re.IGNORECASE
    )
    
    english_date_pattern = re.compile(
        r"""^\s*                # optional leading spaces
        Date\s*[:：]?\s*        # "Date:" or "Date"
        (?:
            # e.g. "03 Rabi-ul-Akhir 1446 / 07 October 2024"
            \d{1,2}(?:st|nd|rd|th)?\s+          # day with optional suffix
            [A-Za-z\u0600-\u06FF\-\sꜤĀāḤḥḤḤḍḏḍḍīīūūʼ]+   # month (handles Arabic translits)
            \s*(?:\d{3,4}\s*(?:AH|H|Hijri)?)?   # optional year + era
            (?:\s*[–/]\s*                       # slash or dash separator
                (?:\d{1,2}(?:st|nd|rd|th)?\s*)? # optional day
                [A-Za-z\u0600-\u06FF\-\s]+      # Gregorian month
                \s*\d{2,4}(?:\s*CE)?            # Gregorian year + optional CE
            )?
            |
            # e.g. "Shawwal ul Mukarram 1444 Hijri/ May 10"
            [A-Za-z\u0600-\u06FF\-\s]+
            \s*\d{3,4}\s*(?:AH|H|Hijri)?
            (?:\s*[–/]\s*[A-Za-z]+\s*\d{1,2}(?:st|nd|rd|th)?)?
            |
            # shorter forms like "Jumadal Oolaa 12"
            [A-Za-z\u0600-\u06FF\-\s]+\d{1,2}
        )\s*$
        """,
        re.VERBOSE | re.IGNORECASE
    )
    
    answered_verified_written_pattern = re.compile(
        r"""^\s*
        (?:Answered\s*By|Answered\s*by|Verified\s*by|Written\s*by|Translated\s*by)   # prefixes
        \s*[:：]?\s*                           # optional colon or special colon
        (?:Mufti|Maulana|Abu|Abul|Abul\-Faizan|Abdul|Abū|Abūl)?                     # optional Islamic title
        [\s\-]*                                # optional spaces or hyphen
        [A-Za-z\u0600-\u06FF‘’ʻʿꜤĀāḤḥḤḤḍḏḍḍīīūūḤḤḤṬṭṬṬḲḳQāqĀāéÉêÊóÓīĪûÛʼ\s\.]+   # main name (supports diacritics)
        (?:Attari|al\-Madani|Madani|Chishti|Qadiri|Raza|Hashim\s*Khan|Qasim|Ali\s*Asghar)? # common endings
        \s*$
        """,
        re.VERBOSE | re.IGNORECASE
    )
    
    urdu_author_pattern = re.compile(
        r"""^\s*
        (?:مجیب|مصدق|مؤلف)\s*[:：]?\s*        # Prefix like مجیب / مصدق / مؤلف
        (?:ابو|ابوالحسن|ابو محمد|مفتی|مولانا|سید)?\s* # Optional title
        [؁؎؏ؘؙؚؓؔؕؖؗء-ۿٰٖٜٟٗ٘ٙٚٛٝٞ\s‌‍ـ\u0600-\u06FF]+  # Main name (Urdu letters and diacritics)
        (?:عطاری|مدنی|قادری|چشتی|رضوی|مدّظلّہ\s*العالی)?  # Common suffixes
        \s*$
        """,
        re.VERBOSE
    )
    
    garbage_exact_matches = [
        "عبدہ المذنب محمد نوید چشتی عفی عنہ",
        "عبدالرب شاکرعطاری مدنی",
        "ابو رجا محمد نور المصطفیٰ عطاری مدنی",
        "ابو احمد محمد انس رضا عطاری مدنی",
        "ابوصدیق محمد ابوبکر عطاری",
        "مولانا محمد نوید چشتی عطاری مدنی",
        "محمد عرفان مدنی عطاری",
        "ابو حذیفہ محمد شفیق عطاری",
        "ابومحمد محمد فرازعطاری مدنی",
        "ابو الحسن ذاکر حسین عطاری مدنی",
        "ابوواصف محمد آصف عطاری",
        "ابوالحسن ذاکر حسین عطاری مدنی",
        "مفتی ابومحمد  علی اصغر عطاری  مدنی		                                                         المتخصص فی الفقہ الاسلامی",
        "ابو الحسن رضا محمدعطاری مدنی",
        "مفتی ابومحمد علی اصغر عطاری مدنی",
        "مفتی محمد   ہاشم خان عطاری",
        "عبدہ المذنب محمد فضیل رضا العطاری",
        "Islamic Economics Centre Darulifta Ahlesunnat (Dawat e islami)",
        "مرکز الاقتصا د الاسلامی دار الافتاء اہلسنت (دعوت اسلامی)",
        "المتخصص فی الفقہ الاسلامی",
        "واللہ اعلم  عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
        "واللہ اعلم عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
        "اٰمِیْن بِجَاہِ النَّبِیِّ الْاَمِیْن صلَّی اللہ تعالٰی علیہ واٰلہٖ وسلَّم",
        "وَاللہُ اَعْلَمُ  عَزَّوَجَلَّ  وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
        "وَاللہُ اَعْلَمُ عزّوجل وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
        "وَاللہُ اَعْلَمُ  عَزَّوَجَلّ  وَ رَسُوْلُہٗ اَعْلَم   صلَّی اللہ علیہ واٰلہٖ وسلَّم",
        "وَاللہُ اَعْلَمُ عَزَّوَجَلّ وَ رَسُوْلُہٗ اَعْلَم صلَّی اللہ علیہ واٰلہٖ وسلَّم",
        "و اللہ اعلم عزوجل ورسولہ اعلم   صلی اللہ تعالیٰ علیہ وآلہ وسلم",
        "وَاللہُ اَعْلَمُ   عَزَّوَجَلَّ   وَ رَسُوْلُہٗ اَعْلَم   صَلَّی اللّٰہُ عَلَیْہِ واٰلِہٖ وَسَلَّم",
        "وَاللہُ اَعْلَمُ  عَزَّوَجَلَّ  وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
        "وَاللہُ اَعْلَمُ   عَزَّوَجَلَّ   وَ رَسُوْلُہٗ اَعْلَم   صَلَّی اللّٰہُ عَلَیْہِ واٰلِہٖ وَسَلَّم",
        "وَاللہُ اَعْلَمُ عزّوجل وَ رَسُوْلُہٗ اَعْلَم  صلَّی اللہ علیہ واٰلہٖ وسلَّم",
        "وَاللہُ اَعْلَمُ  عَزَّوَجَلّ  وَ رَسُوْلُہٗ اَعْلَم   صلَّی اللہ علیہ واٰلہٖ وسلَّم",
        "وَاللہُ اَعْلَمُ عَزَّوَجَلّ وَ رَسُوْلُہٗ اَعْلَم صلَّی اللہ علیہ واٰلہٖ وسلَّم",
        "واللہ اعلم عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
        "واللہ اعلم  عزوجل ورسولہ اعلم صلی اللہ تعالیٰ علیہ وآلہ وسلم",
        "اٰمِیْن بِجَاہِ النَّبِیِّ الْاَمِیْن صلَّی اللہ تعالٰی علیہ واٰلہٖ وسلَّم",
        "و اللہ اعلم عزوجل ورسولہ اعلم   صلی اللہ تعالیٰ علیہ وآلہ وسلم"
        "وَاللہُ اَعْلَمُ عَزَّوَجَلَّ",
    ]
    
    pattern_wallah_ameen = re.compile(
        r"""
        ^\s*(
            (و\s*الل?ہ\s*ا?ع?ل?م\s*(?:عز[\sًٍَُِّْٰ]*و?ج?ل[\sًٍَُِّْٰ]*)?\s*
            (?:و\s*ر\s*س\s*و\s*ل\s*ہ[\sًٍَُِّْٰ]*\s*اَعْلَم)?
            .*?(ص(?:ل|لّٰ?)ی\s*الل?ہ\s*تعال[ٰی]\s*علی[ہ|هِ]\s*و?اٰ?ل[ہ|هِ]\s*وس(?:ل|لّٰ?)م)
            )
            |
            (اٰ?م[یى]ن\s*ب[\sًٍَُِّْٰ]*ج[\sًٍَُِّْٰ]*ا?ہ[\sًٍَُِّْٰ]*\s*النَّب[\sًٍَُِّْٰ]*ی[\sًٍَُِّْٰ]*\s*ال[\sًٍَُِّْٰ]*اَم[\sًٍَُِّْٰ]*ی[\sًٍَُِّْٰ]*ن[\sًٍَُِّْٰ]*.*?(صل(?:ی|ّٰ?)\s*الل?ہ\s*تعال[ٰی]\s*علی[ہ|هِ]\s*و?اٰ?ل[ہ|هِ]\s*وس(?:ل|لّٰ?)م))
        )\s*$
        """,
        re.VERBOSE | re.UNICODE | re.IGNORECASE
    )
    
    chunk = chunk.strip().replace("\u200c", "")  # remove zero-width non-joiners
    
    if (
        garbage_pattern.match(chunk)
        or url_only_pattern.match(chunk)
        or english_date_pattern.match(chunk)
        or answered_verified_written_pattern.match(chunk)
        or urdu_author_pattern.match(chunk)
        or pattern_wallah_ameen.match(chunk)
        or chunk in garbage_exact_matches
    ):
        return True

    return False



def token_len(text: str) -> int:
    return len(config.encoding.encode(text))


def split_by_separators(text: str, separators):
    escaped = []
    for sep in separators:
        if sep in ["\n", "\r\n", "\r", "\u2028", "\u2029"]:
            escaped.append(sep)  # keep raw
        else:
            escaped.append(re.escape(sep))

    regex = "|".join(escaped)
    parts = re.split(f"({regex})", text)

    sentences, temp = [], ""
    for p in parts:
        if p == "":  # only skip real empties
            continue
        temp += p
        if re.fullmatch(regex, p):  # separator matched
            sentences.append(temp.strip())
            temp = ""
    if temp:
        sentences.append(temp.strip())

    return sentences


def smart_merge(chunks, SECONDARY_SEPARATORS):
    merged = []
    i = 0
    carry = ""   # agar last subchunk < MIN ho to next round me merge karna

    while i < len(chunks) or carry:
        # numbering ab hamesha merged length + 1 se hogi
        chunk_num = len(merged) + 1

        # carry ko pehle treat karo
        if carry:
            current = carry
            carry = ""
        else:
            current = chunks[i]
            i += 1

        cur_len = token_len(current)
        logging.info(f"\n[CHUNK {chunk_num}] Start length={cur_len}")

        if cur_len > config.MAX_TOKENS:
            logging.info(f"  → Big chunk (> {config.MAX_TOKENS}), splitting...")
            subchunks = split_by_separators(current, SECONDARY_SEPARATORS)
            logging.info(f"    → Splitting chunk {cur_len} into {len(subchunks)} parts by secondary separators")
            temp_text = ""
            combined = []

            for j, sc in enumerate(subchunks, 1):
                sc_len = token_len(sc)
                logging.info(f"      - Subchunk {j} length={sc_len}")

                temp_text = (temp_text + " " + sc).strip()
                new_len = token_len(temp_text)

                if new_len < config.MIN_TOKENS:
                    logging.info(
                        f"        • Appended subchunk {j}, new group length={new_len} (<{config.MIN_TOKENS})")
                else:
                    combined.append(temp_text)
                    logging.info(
                        f"        • Finalized group at length={new_len} (≥{config.MIN_TOKENS})")
                    temp_text = ""

            if temp_text:
                if token_len(temp_text) >= config.MIN_TOKENS:
                    combined.append(temp_text)
                    logging.info(
                        f"        • Final carryover group length={token_len(temp_text)}")
                else:
                    carry = temp_text
                    logging.info(
                        f"        • Carry forward group length={token_len(temp_text)} (<{config.MIN_TOKENS})")

            for k, cc in enumerate(combined, 1):
                logging.info(f"      ✓ Final subchunk {k} length={token_len(cc)}")

            merged.extend(combined)
            continue

        # agar chota hai aur abhi aur chunks bache hain
        if cur_len < config.MIN_TOKENS and (i < len(chunks)):
            nxt = chunks[i]
            nxt_len = token_len(nxt)
            logging.info(f"  → Small chunk (<{config.MIN_TOKENS}). Next chunk length={nxt_len}")

            if cur_len + nxt_len <= config.MAX_TOKENS:
                new_len = cur_len + nxt_len
                logging.info(
                    f"    ✓ Direct merge current({cur_len}) + next({nxt_len}) = {new_len}")
                current = current + " " + nxt
                i += 1

                # 👇 NEW FIX: agar abhi bhi < config.MIN_TOKENS hai to finalize mat karo, carry banao
                if token_len(current) < config.MIN_TOKENS:
                    carry = current
                    logging.info(f"    • Still <{config.MIN_TOKENS} after merge → carry forward ({token_len(current)})")
                    continue
            else:
                logging.info(f"    ⚠ Direct merge too big: {cur_len+nxt_len} > {config.MAX_TOKENS}")
                subchunks = split_by_separators(nxt, SECONDARY_SEPARATORS)

                if len(subchunks) > 1:
                    logging.info(
                        f"    → Splitting next chunk {nxt_len} into {len(subchunks)} parts by secondary separators")
                    temp_text = current
                    combined = []

                    for j, sc in enumerate(subchunks, 1):
                        sc_len = token_len(sc)
                        logging.info(f"      - Subchunk {j} length={sc_len}")

                        temp_text = (temp_text + " " + sc).strip()
                        new_len = token_len(temp_text)

                        if new_len < config.MIN_TOKENS:
                            logging.info(
                                f"        • Appended subchunk {j}, new group length={new_len} (<{config.MIN_TOKENS})")
                        else:
                            combined.append(temp_text)
                            logging.info(
                                f"        • Finalized group at length={new_len} (≥{config.MIN_TOKENS})")
                            temp_text = ""

                    # agar kuch bacha ho
                    if temp_text:
                        if token_len(temp_text) >= config.MIN_TOKENS:
                            combined.append(temp_text)
                            logging.info(
                                f"        • Final carryover group length={token_len(temp_text)}")
                        else:
                            carry = temp_text
                            logging.info(
                                f"        • Carry forward group length={token_len(temp_text)} (<{config.MIN_TOKENS})")

                    for k, cc in enumerate(combined, 1):
                        logging.info(f"      ✓ Final subchunk {k} length={token_len(cc)}")

                    merged.extend(combined)
                    i += 1
                    continue
                else:
                    logging.info(
                        f"    ✗ Could not split, forced overflow merge. New length={cur_len+nxt_len}")
                    current = current + " " + nxt
                    i += 1

        if current.strip():
            logging.info(f"  ✓ Finalized chunk length={token_len(current)}")
            merged.append(current)

    # ✅ Post-process: Handle last chunk edge cases
    if len(merged) > 1:
        last_len = token_len(merged[-1])
        prev_len = token_len(merged[-2])

        # Case: Last < 100 → always merge
        if last_len < 100:
            merged[-2] = merged[-2] + " " + merged[-1]
            logging.info(
                f"\n🔄 Post-merge Case (<100): Last({last_len}) merged with Prev({prev_len}) → {token_len(merged[-2])}")
            merged.pop(-1)

    return merged
