from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi import FastAPI
from sqlalchemy.engine import make_url

from app.config.settings import DatabaseSettings, get_settings
from app.database.api_store import _database_url


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sqlite_relative_path_resolves_against_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    settings = DatabaseSettings(
        _env_file=None,
        DATABASE_URL="",
        POSTGRES_HOST="",
        SQLITE_DATABASE_PATH="data/test.db",
    )
    url = settings.sqlalchemy_url
    assert url.drivername == "sqlite"
    assert Path(url.database) == (REPO_ROOT / "data" / "test.db").resolve()


def test_database_url_override_is_normalized_to_psycopg():
    settings = DatabaseSettings(
        _env_file=None,
        DATABASE_URL="postgresql+asyncpg://user:secret@localhost/sales",
    )
    assert settings.sqlalchemy_url.drivername == "postgresql+psycopg"
    assert settings.sqlalchemy_url.password == "secret"


def test_postgres_host_builds_psycopg_url_when_database_url_empty():
    settings = DatabaseSettings(
        _env_file=None,
        DATABASE_URL="",
        POSTGRES_HOST="db.internal",
        POSTGRES_PORT=5433,
        POSTGRES_DB="sales_prod",
        POSTGRES_USER="sales_user",
        POSTGRES_PASSWORD="pw!@#secret",
    )
    url = settings.sqlalchemy_url
    assert url.drivername == "postgresql+psycopg"
    assert url.host == "db.internal"
    assert url.port == 5433
    assert url.database == "sales_prod"
    assert url.username == "sales_user"
    assert url.password == "pw!@#secret"


def test_api_database_url_mismatch_logs_warning_without_secrets(monkeypatch, caplog):
    monkeypatch.setenv("API_DATABASE_URL", "sqlite:///data/api_only.db")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:supersecretpw@pg.internal:5432/sales_ai")
    monkeypatch.setenv("POSTGRES_HOST", "")
    get_settings.cache_clear()
    try:
        with caplog.at_level(logging.WARNING):
            resolved = make_url(_database_url())
        assert resolved.drivername == "sqlite"
        assert "supersecretpw" not in caplog.text
        assert any(
            "mismatch" in r.getMessage().lower() or "api" in r.getMessage().lower()
            for r in caplog.records
        )
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_production_refuses_sqlite_on_startup(monkeypatch, tmp_path):
    from fastapi_app import lifespan

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("RAG_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("SECRET_KEY", "a-strong-non-default-prod-secret-key-0123456789")
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{(tmp_path / 'prod.db').as_posix()}")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("POSTGRES_HOST", "")
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="SQLite"):
            async with lifespan(FastAPI()):
                pass
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_startup_logs_dialect_host_and_database_without_password(
    monkeypatch, tmp_path, capsys
):
    from fastapi_app import lifespan

    db_file = (tmp_path / "dev.db").as_posix()
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("RAG_STORAGE_BACKEND", "memory")
    monkeypatch.setenv("API_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("POSTGRES_HOST", "")
    get_settings.cache_clear()
    try:
        async with lifespan(FastAPI()):
            pass
    finally:
        get_settings.cache_clear()
    captured = capsys.readouterr().out
    assert "database_configured" in captured
    assert "sqlite" in captured
