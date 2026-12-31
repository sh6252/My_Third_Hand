"""Shared setup for the automatic tests: a temporary database and fake models.

Nothing here reaches the real tables, Gemini or OpenAI. The tests create their own database on
the server in TEST_DATABASE_URL, or on the local one from docker-compose, and drop it at the end.
"""
import itertools
import os
import re
import secrets
import zlib
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from backend import main
from backend.answer import Phrases, Reply
from backend.embed_chunks import DIMENSIONS, embed_pieces, embed_whole
from backend.load_chunks import ENV_FILE, replace_chunks

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"
PASSWORD = "a-long-password"
numbers = itertools.count(1)


def server():
    if url := os.environ.get("TEST_DATABASE_URL"):
        return url
    return make_conninfo(host="127.0.0.1", port=5434, dbname="third_hand", user="third_hand",
                         password=dotenv_values(ENV_FILE)["POSTGRES_PASSWORD"], connect_timeout=10)


@pytest.fixture(scope="session")
def connect():
    """Return a function that connects to a new database, which exists only during the tests."""
    name = f"third_hand_test_{secrets.token_hex(4)}"
    with psycopg.connect(server(), autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            address = make_conninfo(server(), dbname=name)
            with psycopg.connect(address, autocommit=True) as conn:
                conn.execute(SCHEMA.read_text(encoding="utf-8"))
            yield lambda: psycopg.connect(address)
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


class FakeGemini:
    """Gives texts that share words close vectors, so a search finds the right chunk."""

    def __init__(self):
        self.models = self
        self.error = None

    def embed_content(self, model, contents, config):
        if self.error:
            raise self.error
        return SimpleNamespace(embeddings=[
            SimpleNamespace(values=self.vector(c.parts[0].text)) for c in contents])

    @staticmethod
    def vector(text):
        values = [0.001] * DIMENSIONS
        for word in re.findall(r"\w+", text.lower()):
            values[zlib.crc32(word.encode()) % DIMENSIONS] += 1
        return values


class FakeOpenAI:
    """Returns the replies that the test prepared, and keeps what was sent."""

    def __init__(self):
        self.responses = self
        self.replies = []
        self.sent = []                   # the inputs of the answer model
        self.error = None

    def reply(self, kind, text="", sources=(), appliances=(), danger=False):
        self.replies.append(Reply(type=kind, text=text, sources=list(sources),
                                  appliances=list(appliances), danger=danger))

    def parse(self, *, input, text_format, **_):
        if self.error:
            raise self.error
        if text_format is Phrases:
            return SimpleNamespace(output_parsed=Phrases(queries=["other words"]))
        self.sent.append(input)
        return SimpleNamespace(output_parsed=self.replies.pop(0))


@pytest.fixture(scope="session")
def server_client(connect):
    with pytest.MonkeyPatch.context() as patch:
        # Before the server starts: starting it already changes the database.
        patch.setattr(main, "connect", connect)
        patch.setattr(main, "openai_client", FakeOpenAI)
        patch.setattr(main, "gemini_client", FakeGemini)
        with TestClient(main.app, raise_server_exceptions=False) as client:
            yield client


@pytest.fixture
def client(server_client):
    main.app.state.openai = FakeOpenAI()
    main.app.state.gemini = FakeGemini()
    return server_client


@pytest.fixture
def openai(client):
    return main.app.state.openai


@pytest.fixture
def gemini(client):
    return main.app.state.gemini


class Account:
    """A registered user, and the requests they send."""

    def __init__(self, client, connect):
        self.email = f"user{next(numbers)}@example.com"
        reply = client.post("/register", json={"email": self.email, "password": PASSWORD})
        assert reply.status_code == 201
        self.id, self.token = reply.json()["id"], reply.json()["token"]
        self.client, self.connect = client, connect

    def send(self, method, path, **options):
        headers = {"Authorization": f"Bearer {self.token}"}
        return self.client.request(method, path, headers=headers, **options)

    def ask(self, question, **more):
        return self.send("POST", "/questions", json={"question": question, **more})

    def upload(self, content, kind="oven", model="X1", **more):
        return self.send("POST", "/devices", data={"type": kind, "model": model, **more},
                         files={"file": ("manual.pdf", content, "application/pdf")})

    def device_ids(self, archived=False):
        reply = self.send("GET", "/devices", params={"archived": archived})
        return [device["id"] for device in reply.json()]

    def add_device(self, kind="fridge", model="M1", nickname=None, status="ready", pages=None):
        """Add a device directly to the database. pages: {page number: text}."""
        with self.connect() as conn, conn.cursor() as cur:
            device_id = cur.execute(
                "INSERT INTO devices (user_id, type, model, nickname, status) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (self.id, kind, model, nickname, status)).fetchone()[0]
            replace_chunks(cur, device_id, [
                {"chapter": None, "page": page, "text": text}
                for page, text in (pages or {}).items()])
            embed_whole(FakeGemini(), conn)
            embed_pieces(FakeGemini(), conn)
        return device_id


@pytest.fixture
def new_user(client, connect):
    return lambda: Account(client, connect)


@pytest.fixture
def user(new_user):
    return new_user()
