import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY") or ""

MODEL_NAME = "groq:llama-3.3-70b-versatile"  # chat

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

OBSIDIAN_PATH = "/home/edgar/obsidian-vault"

IGNORE_PATTERNS = ["README.md", "*-folder.md", "*.canvas", "*.py", "*.sh.md"]

VECTORSTORE_PATH = "vectorstore"
