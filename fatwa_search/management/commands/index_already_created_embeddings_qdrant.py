import pymysql
import logging
from django.core.management.base import BaseCommand
import json

from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct # Import PointStruct
import config # Assuming config.py has your FATWA_SEARCH_INDEX_NAME and other settings


class Command(BaseCommand):
    help = 'Indexes fatwa chunks into Qdrant'

    def handle(self, *args, **options):
        logging.basicConfig(level=logging.INFO)
        logging.info("Starting chunk indexing...")

        qdrant_client = QdrantClient(host=config.QDRANT_HOST, api_key=config.QDRANT_API_KEY, port=config.QDRANT_PORT)

        logging.info(f"Collection: {qdrant_client.get_collections()}")
       

        logging.info(f"qdrant_client : {qdrant_client}")
        while True:
            chunks = self.get_chunks()
            if not chunks:
                logging.info("All chunks are indexed. Exiting.")
                break

            points_to_upsert = []
            for chunk_data in chunks:
                chunk_text = chunk_data.get("chunk")
                qdrant_point_id = int(chunk_data.get("id")) 

                if not chunk_text:
                    logging.warning(f"No chunk text for ID {qdrant_point_id}. Skipping.")
                    continue

                if int(chunk_data.get("is_indexed")) == 1:
                    continue

                if not all([chunk_data.get("fatwa_id"), chunk_data.get("chunk_type")]):
                    continue

                try:
                    embedding_vector = json.loads(chunk_data.get("embeddings"))            
                except (json.JSONDecodeError, TypeError, ValueError) as e:
                    logging.error(f"Invalid embedding format for ID {qdrant_point_id}: {e}. Skipping.")
                    continue

                payload_data = {
                    'page_content': chunk_text,
                    'metadata' : {
                        "id": chunk_data.get("id"),
                        "fatwa_id": chunk_data.get("fatwa_id"),
                        "chunk_type": chunk_data.get("chunk_type"),
                        "manual_added": chunk_data.get("manual_added"),                    
                    }
                }

                point = PointStruct(
                    id=qdrant_point_id,
                    vector=embedding_vector,
                    payload=payload_data
                )
                points_to_upsert.append(point)

            if not points_to_upsert:
                logging.info("No valid points in this batch. Continuing to next.")
                continue

            try:
                qdrant_client.upsert(
                    collection_name=config.FATWA_SEARCH_INDEX_NAME,
                    points=points_to_upsert
                )
                logging.info(f"Upserted {len(points_to_upsert)} points.")

                indexed_ids = [p.id for p in points_to_upsert]
                if indexed_ids:
                    id_list_str = ','.join(map(str, indexed_ids))
                    conn = pymysql.connect(
                        host="localhost",
                        user="root",
                        password="",
                        db="iftaqa",
                        charset='utf8mb4',
                        cursorclass=pymysql.cursors.DictCursor
                    )
                    cursor = conn.cursor()
                    cursor.execute(f"UPDATE fatwa_chunks SET is_indexed = 1 WHERE id IN ({id_list_str}) AND is_indexed = 0")
                    conn.commit()
                    logging.info(f"Updated is_indexed for {cursor.rowcount} records.")
                    cursor.close()
                    conn.close()

            except Exception as e:
                logging.error(f"Error during upsert or DB update: {e}", exc_info=True)

        logging.info("Indexing process completed.")



    def get_chunks(self):
        try:
            conn = pymysql.connect(
                host="localhost",
                user="root",
                password="",
                db="iftaqa",
                charset='utf8mb4',
                cursorclass=pymysql.cursors.DictCursor
            )
            cursor = conn.cursor()
            # Fetch a batch of unindexed chunks with non-NULL embeddings
            cursor.execute("SELECT id, chunk, fatwa_id, chunk_type, manual_added, is_indexed, embeddings FROM fatwa_chunks where is_indexed = 0 and embeddings is not NULL limit 100")
            chunks = cursor.fetchall()
            cursor.close()
            conn.close()
            return chunks
        except Exception as e:
            logging.error(f"Error connecting to DB in get_chunks: {e}", exc_info=True)
            return []

