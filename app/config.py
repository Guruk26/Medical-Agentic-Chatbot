import os  # Standard module for reading/setting environment variables and checking file paths
import certifi  # Provides Mozilla's up-to-date CA bundle path for SSL/TLS verification
from dotenv import load_dotenv  # Loads key-value pairs from a .env file into os.environ

# --- AUTOMATIC SSL FIX FOR CONDA/PYTHON ENVIRONMENTS ---
ssl_cert = os.environ.get('SSL_CERT_FILE')  # Check if a custom SSL certificate path is already set
if ssl_cert and not os.path.exists(ssl_cert):  # If set, verify that the file actually exists on disk
    os.environ['SSL_CERT_FILE'] = certifi.where()  # Fallback to certifi's CA bundle if broken
elif not ssl_cert:  # If no SSL_CERT_FILE variable is set at all
    os.environ['SSL_CERT_FILE'] = certifi.where()  # Point SSL verification to certifi's CA bundle
# --------------------------------------------------------

load_dotenv()  # Populate environment variables from .env before Pydantic reads Settings
from pydantic_settings import BaseSettings, SettingsConfigDict  # Typed config loader backed by env/.env



class Settings(BaseSettings):  # Application configuration schema loaded from environment variables
    gemini_api_key: str = ''  # API key for Google Gemini services
    pinecone_api_key: str = ''  # API key for Pinecone vector database access
    tavily_api_key: str = ''  # API key for Tavily web search tool
    pinecone_index: str = 'medical-agent-demo'  # Target Pinecone index name for vector storage/retrieval
    google_api_key_chat_model: str = 'gemini-3.5-flash'  # Default Gemini model used for text/chat generation
    google_embed_model: str = 'gemini-embedding-001'  # Embedding model used to vectorize text chunks
    google_vision_model: str = 'gemini-3.5-flash'  # Multimodal Gemini model used for image analysis
    api_token: str = ''  # Bearer/app token for authenticating API requests
    allowed_origins: str = 'http://localhost:8000,http://127.0.0.1:8000'  # Comma-separated CORS origins
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')  # Read from .env; ignore extra keys

settings = Settings()  # Instantiate global settings object for import across the project