import gradio as gr
import requests
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parent.parent

client = chromadb.PersistentClient(
    path=str(BASE_DIR / "db_advanced")
)

ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434/api/embeddings"
)

collection = client.get_collection(
    name="frankenstein",
    embedding_function=ef
)


def query_nomic(question):

    # Measure retrieval time
    start_time = time.perf_counter()

    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    retrieval_time = time.perf_counter() - start_time

    context = "\n\n".join(results["documents"][0])

    prompt = f"Using ONLY this context:\n{context}\n\nAnswer: {question}"

    # Measure generation time
    start_generation = time.perf_counter()

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:3b",
            "prompt": prompt,
            "stream": False
        }
    )

    response.raise_for_status()

    generation_time = time.perf_counter() - start_generation

    answer = response.json().get("response", "Error")

    metrics = (
        f"Retrieval time: {retrieval_time:.3f} seconds\n"
        f"Generation time: {generation_time:.3f} seconds"
    )

    return answer, context, metrics


gui = gr.Interface(
    fn=query_nomic,
    inputs="text",
    outputs=[
        gr.Textbox(label="Answer"),
        gr.Textbox(label="Context Used", lines=25),
        gr.Textbox(label="Performance")
    ],
    title="Frankenstein RAG - Nomic",
    description="Uses Nomic for embeddings and Qwen for generation."
)

gui.launch(server_port=8002)