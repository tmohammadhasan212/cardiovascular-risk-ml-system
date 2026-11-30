"""Pytest configuration and shared test database fixtures."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.connection import Base, get_db
from app.database.models import ModelVersion, PredictionRecord, PredictionReceipt  # noqa: F401
from app.main import app

# Single shared in-memory test database with StaticPool
test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(
    autocommit=False, autoflush=False, bind=test_engine
)
Base.metadata.create_all(bind=test_engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


# Set the global override once
app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
def clean_db():
    """Clear database records before each test to maintain state isolation."""
    db = TestingSessionLocal()
    db.query(PredictionReceipt).delete()
    db.query(PredictionRecord).delete()
    db.query(ModelVersion).delete()
    db.commit()
    db.close()
    yield


@pytest.fixture
def client():
    """Test client fixture configured with test database."""
    return TestClient(app)


@pytest.fixture
def operator_client(monkeypatch):
    """Explicit private-history configuration for persistence integration tests."""
    from pydantic import SecretStr
    from src.config import settings
    key = 'test-only-history-operator-fixture-key-000000'
    monkeypatch.setattr(settings, 'HISTORY_ENABLED', True)
    monkeypatch.setattr(settings, 'HISTORY_API_KEY', SecretStr(key))
    return TestClient(app, headers={'Authorization': f'Bearer {key}'})
