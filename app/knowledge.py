from functools import lru_cache  # Caches function return values so clients are initialized only once
from pinecone import Pinecone, ServerlessSpec  # Pinecone client and serverless index configuration helper
from google import genai  # Official Google GenAI SDK for Gemini and embeddings
from app.config import settings  # Shared application configuration loaded from env/.env

@lru_cache  # Memoize clients() so repeated calls reuse the same connections
def clients():
    if not settings.gemini_api_key or not settings.pinecone_api_key:  # Ensure required keys are configured
        raise ValueError("Gemini and Pinecone API keys must be set in the environment variables.")  # Fail fast on missing keys
    return genai.Client(api_key=settings.gemini_api_key), Pinecone(api_key=settings.pinecone_api_key)  # Return (genai client, Pinecone client) tuple

def ensure_index():
    _, pc = clients()  # Unpack only the Pinecone client; ignore the Gemini client
    if not pc.has_index(settings.pinecone_index):  # Create the index only if it does not already exist
        pc.create_index(name=settings.pinecone_index,
                        dimension=1536, 
                        metric='cosine', 
                        spec=ServerlessSpec(cloud='aws', region='us-east-1'))  # Provision serverless index on AWS us-east-1
        return pc.Index(settings.pinecone_index)  # Return handle to the newly created index


def embed(texts: list[str]) -> list[list[float]]:
    ai, _ = clients()  # keep this if your clients() helper still returns a 2-tuple

    response = ai.models.embed_content(  # Request embeddings for a batch of input strings
        model=settings.google_embed_model,  # e.g. "text-embedding-004" or current Gemini embedding model
        contents=texts,  # Texts to convert into embedding vectors
    )
    return [item.values for item in response.embeddings]  # Extract raw float vectors from the SDK response

def search_kb(query, top_k=5):
    index = ensure_index()  # Get/create the Pinecone index handle
    vector = embed([query])[0]  # Embed the search query into a single vector
    result = index.query(vector=vector, top_k=top_k, include_metadata=True)  # Query nearest neighbors with stored metadata
    return [{'page': m.metadata.get('page'), 'text': m.metadata.get('text',''), 'score': round(m.score,3), 'source': 'Gale Encyclopedia (2002)'} for m in result.matches if m.score >= 0.30]  # Filter low-similarity matches and format results