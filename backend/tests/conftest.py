"""Test fixtures: in-memory MongoDB + ASGI test client."""
import asyncio
import io
import os

import pytest
import pytest_asyncio
from mongomock_motor import AsyncMongoMockClient

os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret")
os.environ.setdefault("MONGODB_URI", "mongodb://localhost:27017")

from app import database  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest_asyncio.fixture
async def mongo_db():
    client = AsyncMongoMockClient()
    db = client["agileworld_test"]
    database.set_db(db)
    yield db


@pytest_asyncio.fixture
async def app(mongo_db):
    application = create_app()
    yield application


@pytest_asyncio.fixture
async def client(app):
    from httpx import ASGITransport, AsyncClient

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


def png_bytes(color=(180, 120, 90), size=(64, 64)) -> bytes:
    """Generate a tiny solid-color PNG for upload tests."""
    from PIL import Image

    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
