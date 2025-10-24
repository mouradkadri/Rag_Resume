import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- API Keys ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY environment variable not set.")

# --- Model Configuration ---
LLM_MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- Database Configuration ---
CHROMA_PERSIST_DIR = "./db_data/chroma_db"
CHROMA_COLLECTION_NAME = "resume_matcher"

# --- Data Paths ---
KNOWLEDGE_BASE_PATH = "./data/knowledge_base/skills_kb.json"
OUTPUT_DIR = "./outputs"