import pymysql
import logging
import json
from django.core.management.base import BaseCommand
from langchain_core.documents import Document
from langchain.embeddings import OpenAIEmbeddings
import config

class Command(BaseCommand):
    help = 'Create OpenAI embedding using text-embedding-large-3 model'

    def handle(self, *args, **options):
        logging.basicConfig(level=logging.INFO)
        logging.info("Starting create embedding")

        chunks = self.get_chunks()
        if not chunks:
            logging.info("No chunks found.")
            return

        embeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            api_key=config.OPENAI_API_KEY_FATWA_SEARCH
        )

        conn = pymysql.connect(
            host="localhost",
            user="root",
            password="",
            db="fatwaqa",
            charset='utf8mb4',
            cursorclass=pymysql.cursors.DictCursor
        )
        cursor = conn.cursor()

        results = []

        for i, chunk_data in enumerate(chunks):
            logging.info(f"Processing {i+1}/{len(chunks)}: ID {chunk_data.get('id')}")

            chunk_text = chunk_data.get("chunk")
            id = chunk_data.get("id")

            if not chunk_text or int(chunk_data.get("is_indexed")) == 1:
                continue

            # Generate embedding
            try:
                embedding_vector = embeddings.embed_query(chunk_text)
            except Exception as e:
                logging.error(f"Embedding error for ID {id}: {e}")
                continue

            # Save embedding as JSON string
            try:
                embedding_json = json.dumps(embedding_vector)
                update_query = "UPDATE fatwa_chunks SET embedding = %s, is_indexed = 1 WHERE id = %s"
                cursor.execute(update_query, (embedding_json, id))
                conn.commit()
                logging.info(f"Embedding stored for ID: {id}")
                results.append({"id": id, "action": "indexed"})
            except Exception as e:
                logging.error(f"MySQL update error for ID {id}: {e}")

        cursor.close()
        conn.close()
        logging.info(f"Indexing completed. Total indexed: {len(results)}")

    def get_chunks(self):
        try:
            conn = pymysql.connect(
                host="localhost",
                user="root",
                password="",
                db="fatwaqa",
                charset='utf8mb4',
                cursorclass=pymysql.cursors.DictCursor
            )
            cursor = conn.cursor()
            cursor.execute("SELECT id, chunk, fatwa_id, chunk_type, manual_added, is_indexed FROM fatwa_chunks WHERE is_indexed = 0 AND embedding is NULL ORDER BY id DESC")
            chunks = cursor.fetchall()
            cursor.close()
            conn.close()
            return chunks
        except Exception as e:
            logging.error(f"Error connecting to DB: {e}")
            return []
