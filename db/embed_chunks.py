"""Create Gemini embeddings for chunks that do not have one yet.

Usage: python db/embed_chunks.py [--all]

Running again sends only chunks without an embedding, so nothing is sent twice.
Use --all after changing MODEL: vectors of different models cannot be compared.
"""
import argparse
import sys
import time

from dotenv import dotenv_values
from google import genai
from google.genai import errors, types

from load_chunks import ENV_FILE, connect

MODEL = "gemini-embedding-2"
DIMENSIONS = 1536  # must match the embedding column in schema.sql
BATCH_SIZE = 20
LIMIT_WAIT = 60  # seconds; the free tier allows 100 texts per minute
LIMIT_RETRIES = 2


def gemini_client():
    key = dotenv_values(ENV_FILE).get("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY is missing in .env")
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30_000))


# Questions and chunks are marked differently, as the Gemini embedding guide asks.
def as_query(text):
    return f"task: search result | query: {text}"


def as_document(text):
    return f"title: none | text: {text}"


def embed(client, texts, wait=True):
    """Return one vector per text, in the same order.

    With wait=False a rate limit raises at once, for when a user is waiting.
    """
    for attempt in range(LIMIT_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model=MODEL,
                # Separate Content objects: a plain list of texts gives one shared vector.
                contents=[types.Content(parts=[types.Part.from_text(text=t)]) for t in texts],
                config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS),
            )
            break
        except errors.APIError as error:
            if error.code != 429 or not wait or attempt == LIMIT_RETRIES:
                raise
            print(f"Gemini rate limit reached, waiting {LIMIT_WAIT} seconds")
            time.sleep(LIMIT_WAIT)
    if len(response.embeddings) != len(texts):
        raise RuntimeError("Gemini returned a different number of vectors")
    return [item.values for item in response.embeddings]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="replace existing embeddings")
    args = parser.parse_args()

    client = gemini_client()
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
                vectors = embed(client, [as_document(text) for _, text in batch])
            except errors.APIError as error:
                sys.exit(f"Gemini request failed: {error.code} {error.status}. "
                         f"{start} of {len(rows)} chunks were saved, run again without --all")
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
                    [(str(vector), row[0]) for vector, row in zip(vectors, batch)],
                )
            conn.commit()  # keep finished batches if a later one fails
    print(f"embedded {len(rows)} chunks")


if __name__ == "__main__":
    main()
