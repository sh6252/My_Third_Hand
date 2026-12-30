"""Run the test questions through the answer models and print the answers.

Usage: python tests/check_answers.py gpt-6-luna gpt-6.1-terra --email demo@example.com

Checks automatically only the reply type and the page. Read the text yourself.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from answer import openai_client, search, user_devices, write_answer  # noqa: E402
from embed_chunks import as_query, embed, gemini_client  # noqa: E402
from load_chunks import connect  # noqa: E402


def check(question, kind, pages):
    expected = question.get("type") or ("answer" if question["expected"] else "not_found")
    if kind != expected:
        return f"WRONG TYPE, expected {expected}"
    wanted = {(question["device"], e["page"]) for e in question["expected"]}
    if wanted and not wanted & set(pages):
        return f"WRONG PAGE, expected {sorted(p for _, p in wanted)}"
    return "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--email", required=True)
    args = parser.parse_args()

    questions = json.loads((ROOT / "tests" / "questions.json").read_text(encoding="utf-8"))
    vectors = embed(gemini_client(), [as_query(q["question"]) for q in questions])
    with connect() as conn:
        devices = user_devices(conn, args.email)
        found = [search(conn, args.email, v) for v in vectors]

    client = openai_client()

    def run(job):
        model, q, chunks = job
        try:
            return write_answer(client, q["question"], devices, chunks, model)
        except Exception as error:       # one failure should not hide the other answers
            return "error", type(error).__name__, [], None

    jobs = [(m, q, c) for m in args.models for q, c in zip(questions, found)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, jobs))

    for i, q in enumerate(questions):
        print(f"\n######## {q['id']}. {q['question']}")
        for m, model in enumerate(args.models):
            kind, text, pages, _ = results[m * len(questions) + i]
            print(f"--- {model}: {kind}, {check(q, kind, pages)}\n{text}")

    print("\n######## summary")
    for m, model in enumerate(args.models):
        part = results[m * len(questions):(m + 1) * len(questions)]
        good = sum(check(q, r[0], r[2]) == "ok" for q, r in zip(questions, part))
        usage = [r[3] for r in part if r[3]]
        print(f"{model}: {good} of {len(questions)} ok, input tokens "
              f"{sum(u.input_tokens for u in usage)}, output tokens "
              f"{sum(u.output_tokens for u in usage)}")


if __name__ == "__main__":
    main()
