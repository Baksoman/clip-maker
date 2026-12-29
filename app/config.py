import os
import secrets
from datetime import timedelta
from pathlib import Path
from dotenv import load_dotenv

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

def _load_or_create_secret_key(storage_dir: Path) -> str:
    env_key = os.getenv("SECRET_KEY", "").strip()
    weak_defaults = {"", "clipsmith-secret-key-default-2026", "clipsmith-dev-secret-key-2026"}
    if env_key and env_key not in weak_defaults:
        return env_key
    key_file = storage_dir / ".secret_key"
    try:
        storage_dir.mkdir(parents=True, exist_ok=True)
        if key_file.exists():
            stored = key_file.read_text(encoding="utf-8").strip()
            if len(stored) >= 32:
                return stored
        generated = secrets.token_hex(32)
        key_file.write_text(generated, encoding="utf-8")
        return generated
    except Exception:
        return secrets.token_hex(32)

class Config:
    # Storage Paths (needed early for persisted secret key)
    STORAGE_DIR = BASE_DIR / os.getenv("STORAGE_DIR", "storage")
    STORAGE_RESULTS = STORAGE_DIR / "results"
    STORAGE_TEMP = STORAGE_DIR / "temp"

    # Flask & Session Security settings
    SECRET_KEY = _load_or_create_secret_key(STORAGE_DIR)
    DEBUG = os.getenv("FLASK_DEBUG", "False").lower() in ("true", "1", "yes")
    FLASK_PORT = int(os.getenv("FLASK_PORT", 5000))
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_PATH = "/"
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "False").lower() in ("true", "1", "yes")
    PERMANENT_SESSION_LIFETIME = timedelta(days=7)

    # Google OAuth 2.0 (optional)
    GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "").strip()

    # Application root for proxy deployment (optional, auto-detected if not set)
    APPLICATION_ROOT = os.getenv("APPLICATION_ROOT", "").rstrip("/") or "/"
    
    # Upload settings (set to 0 for unlimited, or set max in bytes)
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", 0)) or None  # 0 = unlimited

    # Hardware & Performance
    DEVICE = os.getenv("DEVICE", "cuda")  # 'cuda' or 'cpu'
    COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float16")  # 'float16' or 'int8'
    OMP_NUM_THREADS = int(os.getenv("OMP_NUM_THREADS", 4))

    # Speech-to-text (WhisperX)
    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "medium")
    WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "auto")

    # Clipping defaults
    DEFAULT_MIN_DURATION = int(os.getenv("DEFAULT_MIN_DURATION", 25))
    DEFAULT_MAX_DURATION = int(os.getenv("DEFAULT_MAX_DURATION", 60))
    CLEANUP_TEMP = os.getenv("CLEANUP_TEMP", "False").lower() in ("true", "1", "yes")

    # LLM (Ollama)
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
    LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
    LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", 8192))

    # Video & FFmpeg
    VIDEO_ENCODER = os.getenv("VIDEO_ENCODER", "h264_nvenc")
    VIDEO_PRESET = os.getenv("VIDEO_PRESET", "p4")

    # Database
    db_env = os.getenv("DATABASE_URL")
    if db_env:
        if db_env.startswith("sqlite:///") and not os.path.isabs(db_env.replace("sqlite:///", "")):
            # convert relative sqlite path to absolute
            rel_path = db_env.replace("sqlite:///", "")
            SQLALCHEMY_DATABASE_URI = f"sqlite:///{BASE_DIR / rel_path}"
        else:
            SQLALCHEMY_DATABASE_URI = db_env
    else:
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{STORAGE_DIR / 'clipsmith.db'}"

    SQLALCHEMY_TRACK_MODIFICATIONS = False
