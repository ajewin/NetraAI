"""Database engine, password hashing, schema migration, and user seeding for NetraAI."""

from collections.abc import Generator
import hashlib
import hmac
import os
import secrets

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

load_dotenv()

DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./incidents.db")

connect_args: dict[str, object] = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base declarative class for all SQLAlchemy ORM models."""


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256."""
    actual_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt.encode("utf-8"),
        120_000,
    ).hex()
    return f"pbkdf2_sha256${actual_salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash."""
    parts = (stored_hash or "").split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    _, salt, expected = parts
    candidate = hash_password(password, salt=salt).split("$")[2]
    return hmac.compare_digest(candidate, expected)


def _migrate_sqlite_incidents_columns() -> None:
    """Add newly introduced columns to an existing SQLite incidents table if missing."""
    if not DATABASE_URL.startswith("sqlite"):
        return
    expected_columns = {
        "camera_name": "VARCHAR(255) NOT NULL DEFAULT 'Camera 01'",
        "created_at": "DATETIME",
        "person_count": "INTEGER NOT NULL DEFAULT 0",
        "screenshot_filename": "VARCHAR(255) NOT NULL DEFAULT ''",
        "status": "VARCHAR(32) NOT NULL DEFAULT 'unreviewed'",
        "reviewed_by": "VARCHAR(120)",
        "review_note": "VARCHAR(500)",
    }
    with engine.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(incidents)")).fetchall()
        existing = {row[1] for row in rows}
        for col_name, col_def in expected_columns.items():
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE incidents ADD COLUMN {col_name} {col_def}"))
        # Backfill legacy rows smoothly
        if "created_at" not in existing:
            conn.execute(text("UPDATE incidents SET created_at = timestamp WHERE created_at IS NULL"))
        if "person_count" not in existing:
            conn.execute(text("UPDATE incidents SET person_count = people_count"))
        if "camera_name" not in existing:
            conn.execute(
                text(
                    "UPDATE incidents SET camera_name = COALESCE(video_source, 'Camera 01')"
                )
            )


def ensure_schema_and_seed() -> None:
    """Create database tables, migrate legacy columns, and seed default operators."""
    from backend.models import User  # Imported here to register ORM metadata

    Base.metadata.create_all(bind=engine)
    _migrate_sqlite_incidents_columns()

    db = SessionLocal()
    try:
        if db.query(User.id).first() is None:
            db.add_all(
                [
                    User(
                        username="admin",
                        full_name="System Admin",
                        password_hash=hash_password("admin123"),
                        role="admin",
                    ),
                    User(
                        username="operator",
                        full_name="Duty Operator",
                        password_hash=hash_password("op123"),
                        role="operator",
                    ),
                ]
            )
            db.commit()
    finally:
        db.close()


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and ensure it is closed after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
