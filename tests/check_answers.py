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
from answer import answer_question, openai_client  # noqa: E402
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
    client, gemini, conn = openai_client(), gemini_client(), connect()
    conn.autocommit = True               # read only, shared by the threads
    vectors = embed(gemini, [as_query(q["question"]) for q in questions])

    def run(job):
        model, q, vector = job
        try:
            return answer_question(client, gemini, conn, args.email, q["question"], vector, model)
        except Exception as error:       # one failure should not hide the other answers
            return "error", type(error).__name__, [], False

    jobs = [(m, q, v) for m in args.models for q, v in zip(questions, vectors)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, jobs))

    for i, q in enumerate(questions):
        print(f"\n######## {q['id']}. {q['question']}")
        for m, model in enumerate(args.models):
            kind, text, pages, second = results[m * len(questions) + i]
            print(f"--- {model}: {kind}, {check(q, kind, pages)}"
                  f"{', second search' if second else ''}\n{text}")

    print("\n######## summary")
    for m, model in enumerate(args.models):
        part = results[m * len(questions):(m + 1) * len(questions)]
        good = sum(check(q, r[0], r[2]) == "ok" for q, r in zip(questions, part))
        print(f"{model}: {good} of {len(questions)} ok, "
              f"{sum(r[3] for r in part)} second searches")


if __name__ == "__main__":
    main()
