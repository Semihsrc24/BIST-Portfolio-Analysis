"""Read server configuration from the backend directory regardless of cwd."""
import os
from pathlib import Path
import secrets
import logging

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
JWT_SECRET = os.getenv("JWT_SECRET")
if not JWT_SECRET:
    logging.getLogger(__name__).warning("Temporary JWT key. Set JWT_SECRET to keep sessions across restarts.")
    JWT_SECRET = secrets.token_urlsafe(48)
elif len(JWT_SECRET) < 32:
    raise RuntimeError("JWT_SECRET must contain at least 32 characters")
