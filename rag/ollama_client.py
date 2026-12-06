import os
import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")

def embed(text: str, model: str = "nomic-embed-text") -> list[float]:
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": model, "input": text},
        timeout=180,
    )
    response.raise_for_status()
    data = response.json()
    embeddings = data.get("embeddings")
    if not embeddings:
        raise RuntimeError(f"No embeddings returned: {data}")
    return embeddings[0]

def chat(messages: list[dict], model: str = "qwen2.5-coder:3b") -> str:
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": model, "messages": messages, "stream": False,
              "options": {"temperature": 0.2}},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]
