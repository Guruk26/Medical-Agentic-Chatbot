import os
import certifi
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Fix SSL certificate path on Windows if SSL_CERT_FILE is missing or invalid
ssl_cert = os.environ.get('SSL_CERT_FILE')
if ssl_cert and not os.path.exists(ssl_cert):
    os.environ['SSL_CERT_FILE'] = certifi.where()
elif not ssl_cert:
    os.environ['SSL_CERT_FILE'] = certifi.where()

load_dotenv()  # Load variables from .env into environment


class Settings(BaseSettings):
    # Ollama local server & model settings
    ollama_base_url: str = 'http://localhost:11434'
    ollama_chat_model: str = 'llama3.1:8b'
    ollama_embed_model: str = 'nomic-embed-text'
    ollama_vision_model: str = 'llava'
    ollama_embed_dim: int = 768  # Vector size produced by nomic-embed-text

    # Pinecone vector database settings
    pinecone_api_key: str = ''
    pinecone_index: str = 'medical-agent-ollama'
    pinecone_cloud: str = 'aws'
    pinecone_region: str = 'us-east-1'

    # Tavily web search settings
    tavily_api_key: str = ''

    # Optional API & CORS settings
    api_token: str = ''
    allowed_origins: str = 'http://localhost:8000,http://127.0.0.1:8000'

    # Read from .env and ignore any extra unused keys
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')


settings = Settings()  # Shared settings instance used across the app