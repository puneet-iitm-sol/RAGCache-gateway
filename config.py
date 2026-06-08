# config.py (root re-export)
# The original blueprint placed config at the repo root. The application package
# imports `from app.config import settings`, so the canonical definition lives in
# app/config.py. This shim keeps `import config` working too.
from app.config import Settings, settings

__all__ = ["Settings", "settings"]
