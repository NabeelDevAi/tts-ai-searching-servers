import pymysql
import logging
from django.core.management.base import BaseCommand

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from langchain.vectorstores import Qdrant
from langchain.embeddings import OpenAIEmbeddings
import config
from langchain.embeddings.base import Embeddings  # Make sure this is imported
import json

class Command(BaseCommand):
    help = 'Indexes fatwa chunks into Qdrant'

    def handle(self, *args, **options):
        logging.basicConfig(level=logging.INFO)
        logging.info("Starting chunk indexing...")

        chunks = self.get_chunks()
        # logging.info(f"chunks : {chunks}")
        # return
        if not chunks:
            logging.info("No chunks found.")
            return

        # Setup Qdrant + Embedding
        qdrant_client = QdrantClient(host="localhost", port=6333)
        
        embeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY_FATWA_SEARCH)
        logging.info("before vector store init.")
        vector_store = Qdrant(client=qdrant_client,collection_name=config.FATWA_SEARCH_INDEX_NAME,embeddings=embeddings)
        logging.info("after vector store init.")

        results = []
        last_chunk_id= 0

        for i, chunk_data in enumerate(chunks):
            logging.info(f"chunk_data {chunk_data}")

            chunk_text = chunk_data.get("chunk")
            id = chunk_data.get("id")

            if not chunk_text:
                logging.warning(f"No chunk text for ID {id}. Skipping.")
                continue

            if int(chunk_data.get("is_indexed")) == 1:
                logging.info(f"Chunk ID {id} already indexed. Skipping.")
                continue

            if not all([chunk_data.get("fatwa_id"), chunk_data.get("chunk_type")]):
                logging.error(f"Missing metadata for ID {id}. Skipping.")
                continue

            metadata = {
                "id": id,
                "fatwa_id": chunk_data.get("fatwa_id"),
                "chunk_type": chunk_data.get("chunk_type"),
                "manual_added": chunk_data.get("manual_added")
            }

            document = Document(page_content=chunk_text, metadata=metadata)
            logging.info(f"Type of embedding: {type(chunk_data.get('embedding'))}")
            embedding_vector = json.loads(chunk_data.get("embedding"))

            logging.info(f"Embedding type: {type(embedding_vector)}")
            logging.info(f"Embedding sample: {embedding_vector[:5]}")  # first 5 dimensions

            if not isinstance(embedding_vector, list) or not all(isinstance(x, (int, float)) for x in embedding_vector):
                logging.error(f"Invalid embedding format for ID {id}: {embedding_vector}")
                continue

            logging.info("before add document in vector store.")
            vector_store.add_documents(documents=[document], ids=[id])
            logging.info(f"Chunk ID {id} indexed.")

            results.append({"id": id, "action": "indexed"})
            last_chunk_id = id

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
            cursor.execute("UPDATE fatwa_chunks SET is_indexed = 1 WHERE id <= %s AND is_indexed = 0", (last_chunk_id,))
            conn.commit()
            cursor.close()
            conn.close()

        except Exception as e:
            logging.error(f"Error connecting to DB: {e}")

        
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
            cursor.execute("SELECT id, chunk, fatwa_id, chunk_type, manual_added, is_indexed, embedding FROM fatwa_chunks where is_indexed = 0 and embedding is not NULL limit 5")
            chunks = cursor.fetchall()
            cursor.close()
            conn.close()
            return chunks
        except Exception as e:
            logging.error(f"Error connecting to DB: {e}")
            return []
