"""Measure retrieval on the test questions. Changes nothing in the database.

Usage: python tests/check_search.py --email demo@example.com [--details]

For each expected chunk, prints its place in the results. A chunk counts only
if both the page and the text match, because one page can hold many faults.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "db"))
from embed_chunks import as_query, embed, gemini_client  # noqa: E402
from load_chunks import connect  # noqa: E402

TOP_K = (3, 6, 8)

SEARCH = """
    SELECT c.page, c.text, 1 - LEAST(c.embedding <=> %(vector)s::vector,
                                     (SELECT min(p.embedding <=> %(vector)s::vector)
                                      FROM pieces p WHERE p.chunk_id = c.id)) AS score
    FROM chunks c
    JOIN devices d ON d.id = c.device_id
    JOIN users u ON u.id = d.user_id
    WHERE u.email = %(email)s AND NOT d.archived AND c.embedding IS NOT NULL
      AND (%(device)s::text IS NULL OR d.type = %(device)s)
    ORDER BY score DESC
"""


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
    parser.add_argument("--details", action="store_true", help="print the first results")
    args = parser.parse_args()

    questions = json.loads((ROOT / "tests" / "questions.json").read_text(encoding="utf-8"))
    questions = [q for q in questions if q.get("type") != "clarify"]  # needs a conversation
    vectors = embed(gemini_client(), [as_query(q["question"]) for q in questions])
    with connect() as conn:
        for by_device in (True, False):
            report(conn, questions, vectors, args.email, by_device, args.details)


if __name__ == "__main__":
    main()
