"""Gemini embeddings for the comparison. Kept in a temp file, not in the database."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from google import genai
from google.genai import errors, types

from load_chunks import ENV_FILE

MODEL = "gemini-embedding-2"
DIMENSIONS = 1536
BATCH_SIZE = 20
CACHE = Path(tempfile.gettempdir()) / "third_hand_gemini_vectors.json"


# Formats from the Gemini embedding guide. They replace the task_type setting.
def as_query(text):
    return f"task: search result | query: {text}"


def as_document(text):
    return f"title: none | text: {text}"


def cache_key(text):
    return hashlib.sha256(f"{MODEL}|{DIMENSIONS}|{text}".encode()).hexdigest()


def embed(texts):
    """Return one vector per text, in order. Sends only texts not in the cache."""
    key = dotenv_values(ENV_FILE).get("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY is missing in .env")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30_000))
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    missing = [t for t in dict.fromkeys(texts) if cache_key(t) not in cache]
    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start:start + BATCH_SIZE]
        try:
            response = client.models.embed_content(
                model=MODEL,
                # Separate Content objects: a plain list gives one shared vector.
                contents=[types.Content(parts=[types.Part.from_text(text=t)]) for t in batch],
                config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS),
            )
        except errors.APIError as error:
            sys.exit(f"Gemini request failed: {error.code} {error.status}. "
                     f"{start} of {len(missing)} texts were saved, run again to continue")
        if len(response.embeddings) != len(batch):
            sys.exit("Gemini returned a different number of vectors")
        for text, item in zip(batch, response.embeddings):
            cache[cache_key(text)] = item.values
        CACHE.write_text(json.dumps(cache))
    print(f"gemini: sent {len(missing)} texts, {len(texts) - len(missing)} from the temp file")
    return [cache[cache_key(t)] for t in texts]
