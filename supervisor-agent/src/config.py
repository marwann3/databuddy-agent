"""Central configuration: paths, model name, API key loading."""
import getpass
import os
from pathlib import Path

try:  # optional: load a local .env file when running outside Colab
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "sales.csv"
OUTPUT_DIR = ROOT / "outputs"
KB_DIR = ROOT / "knowledge_base" / "raw"
CHROMA_DIR = ROOT / "chroma_db"
CHROMA_COLLECTION = "databuddy_kb"
TICKETS_PATH = ROOT / "tickets" / "tickets.json"
EVAL_DIR = ROOT / "evaluation"

# Groq shut down llama-3.3-70b-versatile for free keys on 16 Aug 2026.
# openai/gpt-oss-120b is the replacement Groq recommends. Override with GROQ_MODEL.
DEFAULT_MODEL = "openai/gpt-oss-120b"
GROQ_API_BASE = "https://api.groq.com/openai/v1"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def get_model_name() -> str:
    return os.getenv("GROQ_MODEL", DEFAULT_MODEL)


def ensure_api_key() -> str:
    """Return the Groq key from env, Colab Secrets, or a hidden prompt (never hard-coded)."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            from google.colab import userdata  # type: ignore

            key = userdata.get("GROQ_API_KEY")
        except Exception:
            key = None
    if not key:
        key = getpass.getpass("Groq API key: ")
    os.environ["GROQ_API_KEY"] = key
    return key
