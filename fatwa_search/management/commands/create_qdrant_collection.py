from django.core.management.base import BaseCommand
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import config

class Command(BaseCommand):
    
    help = "Create Qdrant collection"

    def handle(self, *args, **options):
        # Direct function definition
        def create_qdrant_collection(
            collection_name: str = config.FATWA_SEARCH_INDEX_NAME,
            vector_size: int = 3072,
            host: str = config.QDRANT_HOST,
            port: int = config.QDRANT_PORT,
            api_key: str = config.QDRANT_API_KEY
        ):
            
            client = QdrantClient(host=host, port=port, api_key=api_key)

            if not client.collection_exists(collection_name=collection_name):
                client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE  # Recommended for OpenAI embeddings
                    )
                )
                print(f"✅ Collection '{collection_name}' created.")
            else:
                print(f"ℹ️ Collection '{collection_name}' already exists.")

            return client

        # Call the function
        create_qdrant_collection()

        self.stdout.write(self.style.SUCCESS("Qdrant collection creation complete."))
