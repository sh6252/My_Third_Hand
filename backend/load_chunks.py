"""Load the chunks of one manual into the database.

Usage: python -m backend.load_chunks Sources/chunks_fridge.jsonl --email demo@example.com

The user and the device are created if missing. Running again replaces the
device's chunks, including their embeddings.
"""
import argparse
import json
import sys
from pathlib import Path

import psycopg
from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def connect():
    password = dotenv_values(ENV_FILE).get("POSTGRES_PASSWORD")
    if not password:
        sys.exit("POSTGRES_PASSWORD is missing in .env")
    return psycopg.connect(
        host="127.0.0.1", port=5434, dbname="third_hand", user="third_hand",
        password=password, connect_timeout=10,
    )


def read_chunks(path):
    with open(path, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    if not chunks:
        sys.exit(f"No chunks in {path}")
    if len({(c["device"], c["model"]) for c in chunks}) > 1:
        sys.exit(f"More than one device in {path}")
    return chunks


def get_user(cur, email):
    cur.execute("INSERT INTO users (email) VALUES (%s) ON CONFLICT DO NOTHING", (email,))
    return cur.execute("SELECT id FROM users WHERE email = %s", (email,)).fetchone()[0]


def get_device(cur, user_id, device_type, model):
    rows = cur.execute(
        "SELECT id FROM devices WHERE user_id = %s AND type = %s AND model = %s "
        "AND NOT archived",
        (user_id, device_type, model),
    ).fetchall()
    if len(rows) > 1:
        sys.exit("This user has several devices of this type and model")
    if rows:
        return rows[0][0]
    return cur.execute(
        "INSERT INTO devices (user_id, type, model) VALUES (%s, %s, %s) RETURNING id",
        (user_id, device_type, model),
    ).fetchone()[0]


def replace_chunks(cur, device_id, chunks):
    """Return how many old chunks were removed."""
    cur.execute("DELETE FROM chunks WHERE device_id = %s", (device_id,))
    removed = cur.rowcount
    cur.executemany(
        "INSERT INTO chunks (device_id, chapter, page, text) VALUES (%s, %s, %s, %s)",
        [(device_id, c["chapter"] or None, c["page"], c["text"]) for c in chunks],
    )
    return removed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--email", required=True)
    args = parser.parse_args()

    chunks = read_chunks(args.file)
    # One transaction: if anything fails, the old chunks stay.
    with connect() as conn, conn.cursor() as cur:
        user_id = get_user(cur, args.email)
        device_id = get_device(cur, user_id, chunks[0]["device"], chunks[0]["model"])
        removed = replace_chunks(cur, device_id, chunks)
    print(f"device {device_id}: removed {removed}, loaded {len(chunks)} chunks")


if __name__ == "__main__":
    main()
