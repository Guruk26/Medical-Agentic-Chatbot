from functools import lru_cache  # Cache client initialization so connections are reused
import base64  # Encode image bytes for Ollama vision requests
import requests  # Send HTTP requests to the local Ollama server
from pinecone import Pinecone, ServerlessSpec  # Pinecone client and serverless index spec
from app.config import settings  # Shared application configuration loaded from env/.env


@lru_cache  # Memoize clients() so repeated calls reuse the same client instances
def clients():
    if not settings.pinecone_api_key:  # Ensure Pinecone API key is configured
        raise ValueError("PINECONE_API_KEY must be set in the environment variables.")  # Fail fast on missing key
    return None, Pinecone(api_key=settings.pinecone_api_key)  # Keep 2-tuple shape for caller compatibility


def ensure_index():
    _, pc = clients()  # Unpack Pinecone client
    if not pc.has_index(settings.pinecone_index):  # Create index only if it does not already exist
        pc.create_index(
            name=settings.pinecone_index,
            dimension=settings.ollama_embed_dim,  # Match embedding dimension (e.g., 768 for nomic-embed-text)
            metric='cosine',
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )  # Provision serverless index
    return pc.Index(settings.pinecone_index)  # Always return the index handle, new or existing


def embed(texts: list[str]) -> list[list[float]]:
    response = requests.post(
        f"{settings.ollama_base_url.rstrip('/')}/api/embed",
        json={
            "model": settings.ollama_embed_model,  # Local Ollama embedding model
            "input": texts,  # Batch of input strings to embed
        },
        timeout=120,
    )  # Request embeddings from local Ollama
    response.raise_for_status()  # Raise on HTTP errors
    return response.json()["embeddings"]  # Return list of embedding vectors


def search_kb(query, top_k=5):
    index = ensure_index()  # Get or create the Pinecone index handle
    vector = embed([query])[0]  # Embed the search query into a single vector
    result = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=True,
    )  # Query nearest neighbors with stored metadata
    return [
        {
            'page': m.metadata.get('page'),
            'text': m.metadata.get('text', ''),
            'score': round(m.score, 3),
            'source': m.metadata.get('file', 'Gale Encyclopedia (2002)'),
        }
        for m in result.matches
        if m.score >= 0.30
    ]  # Filter low-similarity matches and format results


def chat_ollama(messages: list[dict], model: str | None = None) -> str:
    response = requests.post(
        f"{settings.ollama_base_url.rstrip('/')}/api/chat",
        json={
            "model": model or settings.ollama_chat_model,  # Default to configured Ollama chat model
            "messages": messages,  # Conversation history in Ollama message format
            "stream": False,  # Return full response in one JSON payload
        },
        timeout=180,
    )  # Call local Ollama chat endpoint
    response.raise_for_status()  # Raise on HTTP errors
    return response.json()["message"]["content"]  # Return assistant text


def analyze_image(image_bytes: bytes, prompt: str = "Describe any visible medical findings in this image.") -> str:
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")  # Encode image bytes as base64 for Ollama
    return chat_ollama(
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [encoded_image],  # Attach image to the user message
            }
        ],
        model=settings.ollama_vision_model,  # Use configured Ollama vision model
    )  # Run multimodal vision inference locally