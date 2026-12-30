"""Measure retrieval on the test questions. Changes nothing in the database.

Usage: python tests/check_search.py --email demo@example.com [--model gemini] [--details]

For each expected chunk, prints its place in the results. A chunk counts only
if both the page and the text match, because one page can hold many faults.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "db"))
from embed_chunks import embed, openai_client  # noqa: E402
from load_chunks import connect  # noqa: E402

TOP_K = (3, 6, 8)

SEARCH = """
    SELECT c.page, c.text, 1 - (v.embedding <=> %(vector)s::vector) AS score
    FROM chunks c
    JOIN test_vectors v ON v.chunk_id = c.id
    JOIN devices d ON d.id = c.device_id
    JOIN users u ON u.id = d.user_id
    WHERE u.email = %(email)s AND NOT d.archived
      AND (%(device)s::text IS NULL OR d.type = %(device)s)
    ORDER BY v.embedding <=> %(vector)s::vector
"""


def prepare_vectors(conn, model, questions):
    """Fill a temporary table with chunk vectors and return the question vectors.

    The table disappears when the connection closes.
    """
    conn.execute("CREATE TEMP TABLE test_vectors (chunk_id BIGINT, embedding VECTOR(1536))")
    if model == "openai":
        conn.execute("INSERT INTO test_vectors SELECT id, embedding FROM chunks "
                     "WHERE embedding IS NOT NULL")
        return embed(openai_client(), questions)[0]

    import gemini_vectors as gemini
    rows = conn.execute("SELECT id, text FROM chunks ORDER BY id").fetchall()
    vectors = gemini.embed([gemini.as_document(text) for _, text in rows]
                           + [gemini.as_query(q) for q in questions])
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO test_vectors VALUES (%s, %s::vector)",
                        [(row[0], str(v)) for row, v in zip(rows, vectors)])
    return vectors[len(rows):]


def place(results, expected):
    for number, (page, text, _) in enumerate(results, start=1):
        if page == expected["page"] and expected["contains"] in text:
            return number
    return None


def report(conn, questions, vectors, email, by_device, details):
    print("\n== " + ("only the right device" if by_device else "all devices"))
    places = []
    for q, vector in zip(questions, vectors):
        device = q["device"] if by_device else None
        results = conn.execute(
            SEARCH, {"vector": str(vector), "email": email, "device": device}
        ).fetchall()
        if not results:
            sys.exit(f"No chunks to search for question {q['id']}")
        found = [place(results, e) for e in q["expected"]]
        places += found
        cells = [
            f"p{e['page']}: place {n}, score {results[n - 1][2]:.3f}" if n
            else f"p{e['page']}: MISSING"
            for e, n in zip(q["expected"], found)
        ] or ["no answer expected"]
        print(f"{q['id']}. best score {results[0][2]:.3f} (p{results[0][0]}) | " + " | ".join(cells))
        if details:
            for page, text, score in results[:max(TOP_K)]:
                print(f"     {score:.3f} p{page} {' '.join(text.split())[:90]}")
    for k in TOP_K:
        hits = sum(1 for n in places if n and n <= k)
        print(f"top {k}: {hits} of {len(places)} expected chunks")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", required=True)
    parser.add_argument("--model", choices=("openai", "gemini"), default="openai")
    parser.add_argument("--details", action="store_true", help="print the first results")
    args = parser.parse_args()

    questions = json.loads((ROOT / "tests" / "questions.json").read_text(encoding="utf-8"))
    with connect() as conn:
        vectors = prepare_vectors(conn, args.model, [q["question"] for q in questions])
        for by_device in (True, False):
            report(conn, questions, vectors, args.email, by_device, args.details)


if __name__ == "__main__":
    main()
