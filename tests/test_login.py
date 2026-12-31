"""Registration, login and logout."""
import re

import pytest

from backend import main
from backend.auth import MAX_FAILED
from tests.conftest import PASSWORD

PUBLIC = {("GET", "/version"), ("POST", "/register"), ("POST", "/login"), ("POST", "/logout")}


def login(client, email, password=PASSWORD):
    return client.post("/login", json={"email": email, "password": password})


def test_login_works_with_any_letter_case(client, user):
    reply = login(client, f"  {user.email.upper()} ")
    assert reply.status_code == 200
    user.token = reply.json()["token"]
    assert user.send("GET", "/me").json() == {"id": user.id, "email": user.email}


def test_an_email_registers_once(client, user):
    reply = client.post("/register", json={"email": user.email.upper(), "password": PASSWORD})
    assert reply.status_code == 409


@pytest.mark.parametrize("email, password", [
    ("not-an-email", PASSWORD), ("new@example.com", "short"), ("new@example.com", "x" * 129)])
def test_bad_registration(client, email, password):
    reply = client.post("/register", json={"email": email, "password": password})
    assert reply.status_code == 422
    assert reply.json()["message"] == main.BAD_ACCOUNT


def test_wrong_password_and_unknown_email_look_the_same(client, user):
    wrong = login(client, user.email, "wrong-password")
    unknown = login(client, "nobody@example.com")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_many_wrong_passwords_block_the_email(client, user):
    for _ in range(MAX_FAILED):
        assert login(client, user.email, "wrong-password").status_code == 401
    assert login(client, user.email).status_code == 429


def test_logout_cancels_the_token(user):
    assert user.send("GET", "/me").status_code == 200
    assert user.send("POST", "/logout").status_code == 204
    assert user.send("GET", "/me").status_code == 401


def test_an_old_login_expires(user, connect):
    with connect() as conn:
        conn.execute("UPDATE sessions SET expires_at = now() - interval '1 second' "
                     "WHERE user_id = %s", (user.id,))
    assert user.send("GET", "/me").status_code == 401


def test_password_and_token_are_not_saved_as_they_are(user, connect):
    with connect() as conn:
        saved = str(conn.execute(
            "SELECT u.password_hash, s.token_hash FROM users u JOIN sessions s ON s.user_id = u.id "
            "WHERE u.id = %s", (user.id,)).fetchall())
    assert "scrypt" in saved
    assert PASSWORD not in saved and user.token not in saved


def test_every_other_address_needs_a_login(client):
    """Reads the list from the server, so a new address without a login fails here."""
    checked = 0
    for path, methods in main.app.openapi()["paths"].items():
        for method in methods:
            if (method.upper(), path) in PUBLIC:
                continue
            address = re.sub(r"\{.*?\}", "1", path)
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                # Valid fields, so that only the missing login can stop the request.
                body = ({"data": {"type": "oven", "model": "X1"}, "files": {"file": b"%PDF-"}}
                        if (method, path) == ("post", "/devices")
                        else {"json": {"question": "why?"}} if method == "post" else {})
                reply = client.request(method, address, headers=headers, **body)
                assert reply.status_code == 401, f"{method} {path}"
            checked += 1
    assert checked >= 6
