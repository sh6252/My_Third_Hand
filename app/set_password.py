"""Set or replace the password of an existing user, and log this user out everywhere.

Usage: python app/set_password.py --email demo@example.com

The password is typed twice and is not shown on the screen.
"""
import argparse
import sys
from getpass import getpass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "db"))
from auth import MAX_PASSWORD, MIN_PASSWORD, hash_password, plain_email  # noqa: E402
from load_chunks import connect  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", required=True)
    email = plain_email(parser.parse_args().email)

    with connect() as conn:
        user = conn.execute("SELECT id FROM users WHERE email = %s", (email,)).fetchone()
    if not user:
        sys.exit("There is no user with this email")
    password = getpass(f"New password, {MIN_PASSWORD} to {MAX_PASSWORD} characters: ")
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        sys.exit("The password length is not allowed. Nothing changed")
    if getpass("The same password again: ") != password:
        sys.exit("The passwords are different. Nothing changed")
    with connect() as conn:
        conn.execute("UPDATE users SET password_hash = %s WHERE id = %s",
                     (hash_password(password), user[0]))
        conn.execute("DELETE FROM sessions WHERE user_id = %s", user)
        conn.execute("DELETE FROM failed_logins WHERE email = %s", (email,))
    print("The password was saved")


if __name__ == "__main__":
    main()
