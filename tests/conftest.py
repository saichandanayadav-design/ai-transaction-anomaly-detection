"""Use a disposable SQL schema and a real HTTP server for dashboard tests."""

import os
import socket
import threading
import time
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
import uvicorn
from fastapi.testclient import TestClient
from psycopg import sql
from streamlit.testing.v1 import AppTest

from risk.api import create_app


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        yield "sqlite:///" + str(tmp_path / "events.db")
        return
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL for the PostgreSQL integration tests")
    schema = "demo_" + uuid4().hex
    ident = sql.Identifier(schema)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(ident))
        try:
            yield (url + ("&" if "?" in url else "?") + "options=-csearch_path%3D" + schema)
        finally:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(ident))


@pytest.fixture
def client(database):
    with TestClient(create_app(database)) as api:
        yield api


@pytest.fixture
def panel(monkeypatch, database):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(create_app(database), log_level="error", ws="none")
        )
        worker = threading.Thread(
            target=server.run, kwargs={"sockets": [listener]}, daemon=True
        )
        worker.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            monkeypatch.setenv("API_URL", f"http://127.0.0.1:{port}")
            yield AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "dashboard.py"),
                default_timeout=20,
            )
        finally:
            server.should_exit = True
            worker.join(timeout=10)
