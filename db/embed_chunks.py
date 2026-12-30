"""Create Gemini embeddings for chunks that do not have one yet.

Usage: python db/embed_chunks.py [--all]

A long chunk covers several subjects, so its small pieces also get embeddings.
Running again sends only what has no embedding yet, so nothing is sent twice.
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
PIECE_SIZE = 600  # characters; longer chunks are also searched by their pieces
MIN_PIECE = 30
LIMIT_WAIT = 60  # seconds; the free tier allows 100 texts per minute and 1,000 per day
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


def is_daily_limit(error):
    """Waiting a minute does not help when the limit of the whole day is used up."""
    return (isinstance(error, errors.APIError) and error.code == 429
            and "PerDay" in str(error.details))


def embed(client, texts, wait=True):
    """Return one vector per text, in the same order.

    With wait=False a rate limit raises at once, for when a user is waiting.
    The daily limit always raises at once.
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
            if (error.code != 429 or not wait or attempt == LIMIT_RETRIES
                    or is_daily_limit(error)):
                raise
            print(f"Gemini rate limit reached, waiting {LIMIT_WAIT} seconds")
            time.sleep(LIMIT_WAIT)
    if len(response.embeddings) != len(texts):
        raise RuntimeError("Gemini returned a different number of vectors")
    return [item.values for item in response.embeddings]


def split_pieces(text):
    """Split at line ends into pieces of up to PIECE_SIZE characters. A longer line stays whole."""
    pieces, current = [], ""
    for line in text.split("\n"):
        if current and len(current) + len(line) + 1 > PIECE_SIZE:
            pieces.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    pieces.append(current)
    return [p for p in pieces if len(p.strip()) >= MIN_PIECE]


def embed_pieces(client, conn):
    """Add pieces to long chunks that have none. Return how many pieces were added."""
    rows = conn.execute(
        "SELECT id, text FROM chunks c WHERE length(text) > %s "
        "AND NOT EXISTS (SELECT 1 FROM pieces p WHERE p.chunk_id = c.id) ORDER BY id",
        (PIECE_SIZE,),
    ).fetchall()
    added, batch = 0, []
    for number, (chunk_id, text) in enumerate(rows, start=1):
        batch += [(chunk_id, piece) for piece in split_pieces(text)]
        if batch and (len(batch) >= BATCH_SIZE or number == len(rows)):
            vectors = embed(client, [as_document(piece) for _, piece in batch])
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO pieces (chunk_id, text, embedding) VALUES (%s, %s, %s::vector)",
                    [(*row, str(vector)) for row, vector in zip(batch, vectors)],
                )
            conn.commit()  # only whole chunks, so a failure never leaves half of the pieces
            added += len(batch)
            batch = []
    return added


def failure(error):
    when = " tomorrow (the daily limit is used up)" if is_daily_limit(error) else ""
    return f"Gemini request failed: {error.code} {error.status}. Run again without --all{when}. "


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="replace existing embeddings")
    args = parser.parse_args()

    client = gemini_client()
    with connect() as conn:
        if args.all:
            # Clear first, so a failure never leaves vectors of two models.
            conn.execute("UPDATE chunks SET embedding = NULL")
            conn.execute("DELETE FROM pieces")
            conn.commit()
        rows = conn.execute(
            "SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id"
        ).fetchall()
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start:start + BATCH_SIZE]
            try:
                vectors = embed(client, [as_document(text) for _, text in batch])
            except errors.APIError as error:
                sys.exit(failure(error) + f"{start} of {len(rows)} chunks were saved")
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
                    [(str(vector), row[0]) for vector, row in zip(vectors, batch)],
                )
            conn.commit()  # keep finished batches if a later one fails
        try:
            added = embed_pieces(client, conn)
        except errors.APIError as error:
            sys.exit(failure(error) + "Some pieces are missing")
    print(f"embedded {len(rows)} chunks and {added} pieces")


if __name__ == "__main__":
    main()
