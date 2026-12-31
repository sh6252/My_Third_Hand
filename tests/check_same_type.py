"""Check conversations of a user who owns two appliances of the same type.

Usage: python tests/check_same_type.py --email demo@example.com

Copies the user's fridge twice to a temporary user and changes a few numbers in the second
copy, so the answer shows which manual it came from. The temporary user is deleted at the end.
Checks automatically the reply type, the sources and the numbers. Read the text yourself.
"""
import argparse
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from answer import SAFETY, find_answer, openai_client  # noqa: E402
from embed_chunks import gemini_client  # noqa: E402
from load_chunks import connect, get_user  # noqa: E402

TYPE = "מקרר"
FIRST, SECOND = "המקרר במטבח", "המקרר במרתף"
CHANGES = [("יותר מ 2-דקות", "יותר מ 5-דקות"), ("להמתין  12שעות", "להמתין  48שעות"),
           ("יותר מ 24-שעות", "יותר מ 36-שעות")]



class Message(NamedTuple):
    text: str
    type: str | None                     # what is expected, or None when not checked
    names: list | None                   # devices in the sources
    parts: list                          # texts in the reply
    danger: bool                         # the safety sentence
    options: list | None = []            # devices offered as buttons
    quotes: int | None = None            # the number of the earlier reply that it quotes, from 0


BOTH = [FIRST, SECOND]
TALKS = [
    [("המקרר לא מייצר קרח, כמה זמן צריך לחכות?", "clarify", [], BOTH, False, BOTH),
     ("המקרר במרתף", "answer", [SECOND], ["48"], False),
     ("ואחרי כמה זמן מצפצפת ההתראה כשהדלת פתוחה?", "answer", [SECOND], ["5"], False)],
    [("אחרי כמה זמן המקרר במטבח מצפצף כשהדלת פתוחה?", "answer", [FIRST], ["2"], False),
     ("ובמקרר במרתף?", "answer", [SECOND], ["5"], False)],
    [("אחרי כמה שעות של הפסקת חשמל צריך לזרוק את האוכל הקפוא מהמקרר?",
      "clarify", [], BOTH, False, BOTH),
     ("לא יודעת", "answer", BOTH, ["24", "36", *BOTH], False)],
    [("יוצא עשן מהמקרר", None, None, [], True, None)],
    [("איך מחברים את המקרר ל-WiFi?", "not_found", [], [], False)],
    [("אפשר לשים את הקערה של המיקסר במדיח?", "answer", ["מיקסר"], [], False)],
    [("זה עושה רעש מוזר", "clarify", [], [], False, [*BOTH, "מיקסר"])],
    # The quoted reply is about another appliance than the last messages.
    [("אחרי כמה זמן המקרר במרתף מצפצף כשהדלת פתוחה?", "answer", [SECOND], ["5"], False),
     ("אפשר לשים את הקערה של המיקסר במדיח?", "answer", ["מיקסר"], [], False),
     ("ואיך משביתים את זה?", "answer", [SECOND], [], False, [], 0)],
    [("כמה זמן צריך לחכות עד שהמקרר במטבח מייצר קרח?", "answer", [FIRST], ["12"], False),
     ("ובמקרר במרתף?", "answer", [SECOND], ["48"], False),
     ("ומה עוד לבדוק אם זה לא עזר?", "answer", [FIRST], [], False, [], 0)],
]


def copy_device(conn, source, user_id, nickname, changes):
    new = conn.execute(
        "INSERT INTO devices (user_id, type, model, nickname) "
        "SELECT %s, type, model, %s FROM devices WHERE id = %s RETURNING id",
        (user_id, nickname, source)).fetchone()[0]
    changed = 0
    for old, chapter, page, text in conn.execute(
            "SELECT id, chapter, page, text FROM chunks WHERE device_id = %s ORDER BY id",
            (source,)).fetchall():
        for before, after in changes:
            changed += before in text
            text = text.replace(before, after)
        chunk = conn.execute(
            "INSERT INTO chunks (device_id, chapter, page, text, embedding) "
            "SELECT %s, %s, %s, %s, embedding FROM chunks WHERE id = %s RETURNING id",
            (new, chapter, page, text, old)).fetchone()[0]
        conn.execute("INSERT INTO pieces (chunk_id, text, embedding) "
                     "SELECT %s, text, embedding FROM pieces WHERE chunk_id = %s", (chunk, old))
    if changed != len(changes):
        sys.exit("The manual's text has changed. Update CHANGES in this file")


def check(expected, result):
    kind, text, pages, danger, options, _ = result
    _, wanted_kind, names, parts, wanted_danger, wanted_options, _ = expected
    wrong = []
    if wanted_kind and kind != wanted_kind:
        wrong.append(f"type, expected {wanted_kind}")
    cited = {device for device, _ in pages}
    if names is not None and cited != {n if n == "מיקסר" else f"{TYPE} ({n})" for n in names}:
        wrong.append(f"sources, expected {names}")
    wrong += [f"text, expected {part}" for part in parts if part not in text]
    if danger != wanted_danger:
        wrong.append(f"danger, expected {wanted_danger}")
    if wanted_options is not None and set(options) != set(wanted_options):
        wrong.append(f"options, expected {wanted_options}")
    return "WRONG " + "; ".join(wrong) if wrong else "ok"


def run(client, gemini, conn, email, talk):
    """Return the printed conversation and how many replies were as expected."""
    lines, history, good = [], [], 0
    for expected in (Message(*message) for message in talk):
        quote = None if expected.quotes is None else history[expected.quotes][1]
        result = find_answer(client, gemini, conn, email, expected.text,
                             history=history, quote=quote)
        verdict = check(expected, result)
        good += verdict == "ok"
        lines.append(f"\n> {expected.text}" + (f"   (quoting: {quote})" if quote else "")
                     + f"\n--- {result.type}, {verdict}"
                     f"{', second search' if result.second else ''}\n{result.text}\n"
                     f"{result.pages} {result.options}"
                     + (f"\n{SAFETY}" if result.danger else ""))
        history = [*history, (expected.text, result.text, quote)][-5:]
    return "\n".join(lines), good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", required=True)
    args = parser.parse_args()

    client, gemini = openai_client(), gemini_client()
    email = f"test-{uuid.uuid4()}@example.com"
    with connect() as conn:
        # Never committed, so the temporary user disappears even if the check stops in the middle.
        devices = dict(conn.execute(
            "SELECT d.type, d.id FROM devices d JOIN users u ON u.id = d.user_id "
            "WHERE u.email = %s AND NOT d.archived AND d.status = 'ready'", (args.email,)).fetchall())
        with conn.cursor() as cur:
            user_id = get_user(cur, email)
        copy_device(conn, devices[TYPE], user_id, FIRST, [])
        copy_device(conn, devices[TYPE], user_id, SECOND, CHANGES)
        copy_device(conn, devices["מיקסר"], user_id, None, [])
        try:
            # They share one connection: no other one can see the temporary user.
            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(
                    lambda talk: run(client, gemini, conn, email, talk), TALKS))
        finally:
            conn.rollback()
    for number, (text, _) in enumerate(results, start=1):
        print(f"\n######## conversation {number}\n{text}")
    print(f"\n######## {sum(good for _, good in results)} of {sum(map(len, TALKS))} ok")


if __name__ == "__main__":
    main()
