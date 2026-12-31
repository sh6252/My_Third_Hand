"""Check conversations of a user who owns two appliances of the same type.

Usage: python tests/check_same_type.py --email demo@example.com

Copies the user's fridge twice to a temporary user and changes a few numbers in the second
copy, so the answer shows which manual it came from. The temporary user is deleted at the end.
Checks automatically the reply type, the sources and the numbers. Read the text yourself.
"""
import argparse
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from answer import SAFETY, find_answer, openai_client  # noqa: E402
from embed_chunks import gemini_client  # noqa: E402
from load_chunks import connect, get_user  # noqa: E402

TYPE = "מקרר"
FIRST, SECOND = "המקרר במטבח", "המקרר במרתף"
CHANGES = [("יותר מ 2-דקות", "יותר מ 5-דקות"), ("להמתין  12שעות", "להמתין  48שעות"),
           ("יותר מ 24-שעות", "יותר מ 36-שעות")]

# Each message: text, expected type, names expected in the sources, texts expected in the reply,
# and whether the safety sentence is expected.
TALKS = [
    [("המקרר לא מייצר קרח, כמה זמן צריך לחכות?", "clarify", [], [FIRST, SECOND], False),
     ("המקרר במרתף", "answer", [SECOND], ["48"], False),
     ("ואחרי כמה זמן מצפצפת ההתראה כשהדלת פתוחה?", "answer", [SECOND], ["5"], False)],
    [("אחרי כמה זמן המקרר במטבח מצפצף כשהדלת פתוחה?", "answer", [FIRST], ["2"], False),
     ("ובמקרר במרתף?", "answer", [SECOND], ["5"], False)],
    [("אחרי כמה שעות של הפסקת חשמל צריך לזרוק את האוכל הקפוא מהמקרר?",
      "clarify", [], [FIRST, SECOND], False),
     ("לא יודעת", "answer", [FIRST, SECOND], ["24", "36", FIRST, SECOND], False)],
    [("יוצא עשן מהמקרר", None, None, [], True)],
    [("איך מחברים את המקרר ל-WiFi?", "not_found", [], [], False)],
    [("אפשר לשים את הקערה של המיקסר במדיח?", "answer", ["מיקסר"], [], False)],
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


def check(expected, kind, text, pages, danger):
    _, wanted_kind, names, parts, wanted_danger = expected
    wrong = []
    if wanted_kind and kind != wanted_kind:
        wrong.append(f"type, expected {wanted_kind}")
    cited = {device for device, _ in pages}
    if names is not None and cited != {n if n == "מיקסר" else f"{TYPE} ({n})" for n in names}:
        wrong.append(f"sources, expected {names}")
    wrong += [f"text, expected {part}" for part in parts if part not in text]
    if danger != wanted_danger:
        wrong.append(f"danger, expected {wanted_danger}")
    return "WRONG " + "; ".join(wrong) if wrong else "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", required=True)
    args = parser.parse_args()

    client, gemini = openai_client(), gemini_client()
    email = f"test-{uuid.uuid4()}@example.com"
    good = total = 0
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
            for number, talk in enumerate(TALKS, start=1):
                print(f"\n######## conversation {number}")
                history = []
                for expected in talk:
                    kind, text, pages, danger, second = find_answer(
                        client, gemini, conn, email, expected[0], history=history)
                    result = check(expected, kind, text, pages, danger)
                    good, total = good + (result == "ok"), total + 1
                    print(f"\n> {expected[0]}\n--- {kind}, {result}"
                          f"{', second search' if second else ''}\n{text}\n{pages}"
                          + (f"\n{SAFETY}" if danger else ""))
                    history = [*history, (expected[0], text)][-5:]
        finally:
            conn.rollback()
    print(f"\n######## {good} of {total} ok")


if __name__ == "__main__":
    main()
