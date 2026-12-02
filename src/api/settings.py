import os

from dotenv import load_dotenv

load_dotenv()

API_VERSION = "5.0.0"
MIN_API_KEY_LENGTH = 16


def get_api_key() -> str:
    return os.getenv("API_KEY", "").strip()


def get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    return [o.strip() for o in raw.split(",") if o.strip()]
