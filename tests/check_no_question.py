"""Check messages that ask nothing, such as "it works now" or "thanks".

Usage: python tests/check_no_question.py --email demo@example.com

Needs a fridge, a mixer and an oven. Checks automatically the reply type and the safety
sentence. Read the text yourself.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from answer import SAFETY, find_answer, openai_client  # noqa: E402
from embed_chunks import gemini_client  # noqa: E402
from load_chunks import connect  # noqa: E402

HELP = {"answer", "clarify", "not_found"}    # any reply that treats the message as a question

# Each message: text, accepted types, and whether the safety sentence is expected.
TALKS = [
    [("התנור לא מתחמם", {"answer"}, False),
     ("עכשיו הוא כן התחמם", {"solved"}, False),
     ("זה הסתדר", {"solved"}, False),
     ("תודה רבה", {"small_talk"}, False),
     ("ואיך מנקים את הדלת שלו?", {"answer"}, False)],
    [("המקרר לא מייצר קרח", {"answer"}, False),
     ("זה לא הסתדר", HELP, False),
     ("הסתדר, אבל עכשיו הוא עושה קולות תקתוק", {"answer"}, False)],
    [("יוצא עשן מהמיקסר", HELP, True),
     ("זה הסתדר", {"solved"}, True)],
    [("זה עושה רעש מוזר", {"clarify"}, False),
     ("לא משנה, זה כבר הפסיק", {"solved"}, False)],
    [("שלום", {"small_talk"}, False),
     ("המטרף מקיש בתחתית הקערה", {"answer"}, False)],
    [("תודה, ואפשר לשים את הקערה של המיקסר במדיח?", {"answer"}, False)],
]


def run(client, gemini, email, talk):
    """Return the printed conversation and how many replies were as expected."""
    lines, history, good = [], [], 0
    with connect() as conn:              # one for each conversation, they run together
        for question, wanted, wanted_danger in talk:
            kind, text, pages, danger, _, second = find_answer(
                client, gemini, conn, email, question, history=history)
            ok = kind in wanted and danger == wanted_danger
            good += ok
            lines.append(f"\n> {question}\n--- {kind}, {'ok' if ok else 'WRONG'}"
                         f"{', second search' if second else ''}\n{text}\n{pages}"
                         + (f"\n{SAFETY}" if danger else ""))
            history = [*history, (question, text)][-5:]
    return "\n".join(lines), good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", required=True)
    args = parser.parse_args()

    client, gemini = openai_client(), gemini_client()
    with ThreadPoolExecutor(max_workers=len(TALKS)) as pool:
        results = list(pool.map(lambda talk: run(client, gemini, args.email, talk), TALKS))
    for number, (text, _) in enumerate(results, start=1):
        print(f"\n######## conversation {number}\n{text}")
    print(f"\n######## {sum(good for _, good in results)} of {sum(map(len, TALKS))} ok")


if __name__ == "__main__":
    main()
