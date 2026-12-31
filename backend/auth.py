"""Passwords and logins.

The database keeps only hashes: a copy of it does not reveal a password or let anyone log in.
"""
import base64
import hashlib
import hmac
import secrets
import unicodedata
from threading import Semaphore
from typing import NamedTuple

SESSION_DAYS = 7
MAX_FAILED = 5                           # wrong passwords for one email
WAIT_MINUTES = 15
MIN_PASSWORD = 8
MAX_PASSWORD = 128
COST = (2 ** 16, 8, 2)                   # scrypt n, r, p: slow on purpose, and 64 MB of memory

two_at_a_time = Semaphore(2)             # so many logins together do not use up the memory


class User(NamedTuple):
    id: int
    email: str


def plain_email(email):
    return email.strip().lower()


def scrypt(password, salt, n, r, p):
    # The same letters can be typed as different characters on another keyboard.
    text = unicodedata.normalize("NFC", password).encode()
    with two_at_a_time:
        return hashlib.scrypt(text, salt=salt, n=n, r=r, p=p, maxmem=2 * 128 * n * r, dklen=32)


def hash_password(password):
    salt = secrets.token_bytes(16)
    parts = [base64.b64encode(b).decode() for b in (salt, scrypt(password, salt, *COST))]
    return "$".join(["scrypt", *map(str, COST), *parts])     # the cost can change later


def password_matches(password, saved):
    """saved: from hash_password, or None. None takes as long, so the time reveals nothing."""
    if saved is None:
        scrypt(password, bytes(16), *COST)
        return False
    _, n, r, p, salt, expected = saved.split("$")
    actual = scrypt(password, base64.b64decode(salt), int(n), int(r), int(p))
    return hmac.compare_digest(actual, base64.b64decode(expected))


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def start_session(conn, user_id):
    """Return a secret token that identifies the user in the next requests."""
    token = secrets.token_urlsafe(32)
    conn.execute("DELETE FROM sessions WHERE expires_at < now()")
    conn.execute("INSERT INTO sessions (token_hash, user_id, expires_at) "
                 "VALUES (%s, %s, now() + make_interval(days => %s))",
                 (token_hash(token), user_id, SESSION_DAYS))
    return token


def session_user(conn, token):
    row = conn.execute(
        "SELECT u.id, u.email FROM sessions s JOIN users u ON u.id = s.user_id "
        "WHERE s.token_hash = %s AND s.expires_at > now()", (token_hash(token),)).fetchone()
    return User(*row) if row else None


def end_session(conn, token):
    conn.execute("DELETE FROM sessions WHERE token_hash = %s", (token_hash(token),))


def register(conn, email, password):
    """Return the new user's id, or None when the email already has an account."""
    row = conn.execute("INSERT INTO users (email, password_hash) VALUES (%s, %s) "
                       "ON CONFLICT DO NOTHING RETURNING id",
                       (plain_email(email), hash_password(password))).fetchone()
    return row[0] if row else None


class TooManyAttempts(Exception):
    pass


def check_login(conn, email, password):
    """Return the user's id, or None. The caller must commit in both cases."""
    email = plain_email(email)
    # One attempt at a time for each email, so attempts sent together are all counted.
    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (email,))
    conn.execute("DELETE FROM failed_logins WHERE at < now() - make_interval(mins => %s)",
                 (WAIT_MINUTES,))
    failed = conn.execute("SELECT count(*) FROM failed_logins WHERE email = %s", (email,))
    if failed.fetchone()[0] >= MAX_FAILED:
        raise TooManyAttempts
    row = conn.execute("SELECT id, password_hash FROM users WHERE email = %s", (email,)).fetchone()
    if not password_matches(password, row[1] if row else None):
        conn.execute("INSERT INTO failed_logins (email) VALUES (%s)", (email,))
        return None
    conn.execute("DELETE FROM failed_logins WHERE email = %s", (email,))
    return row[0]
