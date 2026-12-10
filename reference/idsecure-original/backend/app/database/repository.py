"""
IDSecure AI — Unified Database Repository
Uses MongoDB (PyMongo) as the primary database when available, with automatic fallback
to local SQLite when running in an offline/sandbox environment without a MongoDB daemon.
"""

from backend.app.core.config import DB_BACKEND, MONGODB_DB_NAME, MONGODB_URI


def get_store():
    if DB_BACKEND.lower() == "mongodb":
        try:
            from backend.app.database.mongo_store import MongoStore
            return MongoStore(uri=MONGODB_URI, db_name=MONGODB_DB_NAME)
        except Exception as exc:
            print(f"[IDSecure DB] MongoDB unreachable ({exc}); falling back to local SQLite store.")
    return None
