"""Create OpenAI embeddings for chunks that do not have one yet.

Usage: python db/embed_chunks.py [--all]

Running again sends only chunks without an embedding, so nothing is paid twice.
Use --all after changing MODEL: vectors of different models cannot be compared.
"""
import argparse
import sys

from dotenv import dotenv_values
from openai import OpenAI, OpenAIError

from load_chunks import ENV_FILE, connect

MODEL = "text-embedding-3-large"
DIMENSIONS = 1536  # must match the embedding column in schema.sql
BATCH_SIZE = 50


def openai_client():
    key = dotenv_values(ENV_FILE).get("OPENAI_API_KEY")
    if not key:
        sys.exit("OPENAI_API_KEY is missing in .env")
    return OpenAI(api_key=key, timeout=30)


def embed(client, texts):
    """Return one vector per text, in the same order, and the tokens used."""
    response = client.embeddings.create(model=MODEL, input=texts, dimensions=DIMENSIONS)
    items = sorted(response.data, key=lambda item: item.index)
    if len(items) != len(texts):
        sys.exit("OpenAI returned a different number of vectors")
    return [item.embedding for item in items], response.usage.total_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="replace existing embeddings")
    args = parser.parse_args()

    client = openai_client()
    total_tokens = 0
    with connect() as conn:
        if args.all:
            # Clear first, so a failure never leaves vectors of two models.
            conn.execute("UPDATE chunks SET embedding = NULL")
            conn.commit()
        rows = conn.execute(
            "SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id"
        ).fetchall()
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start:start + BATCH_SIZE]
            try:
                vectors, tokens = embed(client, [text for _, text in batch])
            except OpenAIError as error:
                # The full message can include part of the key.
                code = getattr(error, "code", None)
                sys.exit(f"OpenAI request failed: {type(error).__name__} ({code})")
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
                    [(str(vector), row[0]) for vector, row in zip(vectors, batch)],
                )
            conn.commit()  # keep finished batches if a later one fails
            total_tokens += tokens
    print(f"embedded {len(rows)} chunks, {total_tokens} tokens")


if __name__ == "__main__":
    main()
