"""Questions, with a fake model: what is sent to it and what the server does with its reply.

Whether the real model answers correctly is measured by check_answers.py.
"""
import httpx
import pytest
from google.genai import errors
from openai import APIConnectionError, RateLimitError

from backend import main
from backend.answer import NO_QUESTION, NOT_FOUND, SAFETY

ICE = {12: "The ice maker does not work. Check the water tap.", 30: "Warranty and service."}


def openai_error(kind, text="limit"):
    request = httpx.Request("POST", "https://example.com")
    if kind is RateLimitError:
        return RateLimitError(text, response=httpx.Response(429, request=request), body=None)
    return APIConnectionError(message=text, request=request)


def test_the_page_comes_from_the_database(user, openai):
    user.add_device(pages=ICE)
    openai.reply("answer", "Check the tap.", sources=[1, 99])
    reply = user.ask("ice maker does not work").json()
    assert reply == {"type": "answer", "text": "Check the tap.", "safety": None, "options": [],
                     "sources": [{"device": "fridge", "page": 12}]}


def test_an_answer_without_a_real_source_is_not_trusted(user, openai):
    user.add_device(pages=ICE)
    openai.reply("answer", "I made this up.", sources=[99])
    reply = user.ask("ice maker").json()
    assert (reply["type"], reply["text"], reply["sources"]) == ("not_found", NOT_FOUND, [])


def test_second_search_reads_only_new_text(user, openai):
    user.add_device(pages={n: f"subject number {n}" for n in range(1, 10)})
    openai.reply("not_found")
    openai.reply("answer", "Found it.", sources=[1])
    assert user.ask("something else").json()["type"] == "answer"
    first, second = ({n for n in range(1, 10) if f"subject number {n}" in sent}
                     for sent in openai.sent)
    assert (len(first), len(second)) == (6, 3)
    assert not first & second


def test_only_the_users_listed_devices_are_searched(new_user, openai):
    owner, other = new_user(), new_user()
    owner.add_device(pages={1: "ice maker of the owner"})
    hidden = owner.add_device("freezer", pages={1: "ice maker that was removed"})
    owner.send("DELETE", f"/devices/{hidden}")
    other.add_device(pages={1: "ice maker of another user"})

    openai.reply("answer", "Yes.", sources=[1])
    owner.ask("ice maker")
    assert "of the owner" in openai.sent[0]
    assert "removed" not in openai.sent[0] and "another user" not in openai.sent[0]


def test_danger_shows_the_safety_note(user, openai):
    user.add_device(pages=ICE)
    openai.reply("answer", "Unplug it.", sources=[1], danger=True)
    assert user.ask("smoke comes out").json()["safety"] == SAFETY


def test_choosing_between_devices(user, openai):
    user.add_device(nickname="kitchen", pages=ICE)
    user.add_device(nickname="basement", pages=ICE)
    openai.reply("clarify", "Which one?", appliances=[1, 2, 7])
    assert user.ask("no ice").json()["options"] == ["kitchen", "basement"]


def test_empty_short_reply_gets_a_fixed_text(user, openai):
    user.add_device(pages=ICE)
    openai.reply("solved")
    assert user.ask("it works again").json()["text"] == NO_QUESTION["solved"]


def test_conversation_and_quote_reach_the_model(user, openai):
    user.add_device(pages=ICE)
    openai.reply("answer", "Open it.", sources=[1])
    user.ask("how?", quote="check the tap",
             history=[{"question": "no ice", "reply": "check the tap"}])
    assert "User: no ice\nAssistant: check the tap" in openai.sent[0]
    assert '(quoting: "check the tap") how?' in openai.sent[0]


def test_question_without_devices(user):
    reply = user.ask("no ice")
    assert (reply.status_code, reply.json()["message"]) == (409, main.NO_MANUALS)


@pytest.mark.parametrize("body, message", [
    ({"question": "  "}, main.BAD_QUESTION),
    ({"question": "x" * 501}, main.BAD_QUESTION),
    ({"question": "ok", "history": [{"question": "a", "reply": "b"}] * 6}, main.BAD_HISTORY),
])
def test_bad_question(user, body, message):
    reply = user.send("POST", "/questions", json=body)
    assert (reply.status_code, reply.json()["message"]) == (422, message)


@pytest.mark.parametrize("quota, message", [
    ("RequestsPerMinute", main.BUSY), ("RequestsPerDay", main.DAILY_LIMIT)])
def test_search_limit(user, gemini, quota, message):
    user.add_device(pages=ICE)
    gemini.error = errors.ClientError(429, {"error": {"details": [{"quotaId": quota}]}})
    reply = user.ask("no ice")
    assert (reply.status_code, reply.json()["message"]) == (503, message)


def test_answer_limit(user, openai):
    user.add_device(pages=ICE)
    openai.error = openai_error(RateLimitError)
    reply = user.ask("no ice")
    assert (reply.status_code, reply.json()["message"]) == (503, main.BUSY)


def test_failure_does_not_show_or_log_its_details(user, openai, caplog):
    user.add_device(pages=ICE)
    openai.error = openai_error(APIConnectionError, "part-of-a-key")
    reply = user.ask("no ice")
    assert (reply.status_code, reply.json()["message"]) == (500, main.FAILED)
    assert "APIConnectionError" in caplog.text
    assert "part-of-a-key" not in reply.text + caplog.text
