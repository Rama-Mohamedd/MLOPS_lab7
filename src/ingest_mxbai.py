import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parent.parent

original_client = chromadb.PersistentClient(
    path=str(BASE_DIR / "db_advanced")
)

original_collection = original_client.get_collection(
    name="frankenstein"
)


data = original_collection.get(include=["documents"])

documents = data["documents"]
ids = data["ids"]

print(f"Retrieved {len(documents)} existing chunks.")

if not documents:
    raise RuntimeError("The original database is empty.")


client = chromadb.PersistentClient(
    path=str(BASE_DIR / "db_mxbai")
)


ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="mxbai-embed-large",
    url="http://localhost:11434/api/embeddings"
)

collection = client.get_or_create_collection(
    name="frankenstein",
    embedding_function=ef
)


start_time = time.perf_counter()

batch_size = 50

for i in range(0, len(documents), batch_size):

    batch_docs = documents[i:i + batch_size]
    batch_ids = ids[i:i + batch_size]

    collection.upsert(
        documents=batch_docs,
        ids=batch_ids
    )

    print(f"Embedded {i + len(batch_docs)}/{len(documents)} chunks")

elapsed_time = time.perf_counter() - start_time

print("\nIngestion complete!")
print(f"Total chunks: {collection.count()}")
print(f"Embedding time: {elapsed_time:.2f} seconds")
print("Database saved to db_mxbai/")