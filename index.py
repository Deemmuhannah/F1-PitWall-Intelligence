"""Vercel entrypoint: exposes the FastAPI app defined in backend/app/main.py."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))

from app.main import app  # noqa: E402,F401
