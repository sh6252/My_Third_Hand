"""Adding a manual, and removing or restoring a device."""
import subprocess
import time

import pymupdf
import pytest
from google.genai import errors

from backend import main


def pdf():
    """A small manual with two pages."""
    with pymupdf.open() as document:
        for text in ("Clean the oven door with warm water and a soft cloth.",
                     "If the oven light is off, replace the lamp with a new one."):
            document.new_page().insert_text((72, 200), text, fontsize=11)
        return document.tobytes()


def wait_until_read(user, device_id):
    for _ in range(300):
        device = next(d for d in user.send("GET", "/devices").json() if d["id"] == device_id)
        if device["status"] != "processing":
            return device
        time.sleep(0.2)
    pytest.fail("the manual was not read in a minute")


def test_uploaded_manual_answers_a_question(user, openai):
    reply = user.upload(pdf())
    assert reply.status_code == 202
    assert reply.json()["status"] == "processing"
    assert wait_until_read(user, reply.json()["id"])["status"] == "ready"

    openai.reply("answer", "Replace the lamp.", sources=[1])
    answer = user.ask("the oven light is off").json()
    assert answer["type"] == "answer"
    assert answer["sources"] == [{"device": "oven", "page": 2}]


def test_reading_does_not_use_the_servers_input(user, monkeypatch):
    """A server without a window can have a broken input, and then the process cannot start."""
    inputs, run = [], subprocess.run

    def recorded(*args, **options):
        inputs.append(options.get("stdin"))
        return run(*args, **options)

    monkeypatch.setattr(subprocess, "run", recorded)
    assert wait_until_read(user, user.upload(pdf()).json()["id"])["status"] == "ready"
    assert inputs == [subprocess.DEVNULL]


def test_new_manual_hides_the_device_it_replaces(user):
    old = user.add_device("oven", "X1")
    new = user.upload(pdf(), replaces=old).json()["id"]
    assert wait_until_read(user, new)["status"] == "ready"
    assert user.device_ids() == [new]
    assert user.device_ids(archived=True) == [old]


def test_damaged_manual_fails_and_keeps_the_old_device(user):
    old = user.add_device("oven", "X1")
    new = user.upload(b"%PDF-1.7 damaged", replaces=old).json()["id"]
    device = wait_until_read(user, new)
    assert device["status"] == "failed"
    assert device["message"]
    assert user.device_ids() == [old, new]


def test_daily_limit_while_reading(user, gemini, connect):
    gemini.error = errors.ClientError(429, {"error": {
        "status": "RESOURCE_EXHAUSTED", "details": [{"quotaId": "RequestsPerDay"}]}})
    device_id = user.upload(pdf()).json()["id"]
    assert wait_until_read(user, device_id)["status"] == "daily_limit"
    with connect() as conn:
        assert not conn.execute(
            "SELECT 1 FROM chunks WHERE device_id = %s", (device_id,)).fetchone()


def test_file_that_is_not_a_pdf(user):
    reply = user.upload(b"hello")
    assert reply.status_code == 422
    assert reply.json()["message"] == main.BAD_PDF
    assert user.device_ids() == []


@pytest.mark.parametrize("nickname, message", [
    ("", main.NAME_NEEDED), (" Kitchen ", main.NAME_TAKEN)])
def test_same_device_needs_another_name(user, nickname, message):
    user.add_device("oven", "X1", nickname="kitchen")
    reply = user.upload(pdf(), nickname=nickname)
    assert reply.status_code == 422
    assert reply.json()["message"] == message


def test_remove_restore_and_delete(user, connect):
    device = user.add_device(pages={1: "text"})
    path = f"/devices/{device}"
    assert user.send("DELETE", path, params={"forever": True}).status_code == 404   # still listed
    assert user.send("DELETE", path).status_code == 204
    assert (user.device_ids(), user.device_ids(archived=True)) == ([], [device])
    assert user.send("POST", f"{path}/restore").status_code == 200
    assert (user.device_ids(), user.device_ids(archived=True)) == ([device], [])

    user.send("DELETE", path)
    assert user.send("DELETE", path, params={"forever": True}).status_code == 204
    assert (user.device_ids(), user.device_ids(archived=True)) == ([], [])
    with connect() as conn:
        assert not conn.execute("SELECT 1 FROM chunks WHERE device_id = %s", (device,)).fetchone()


def test_device_cannot_be_removed_while_it_is_read(user):
    device = user.add_device(status="processing")
    assert user.send("DELETE", f"/devices/{device}").status_code == 409


def test_restore_when_the_name_is_taken(user):
    old = user.add_device()
    user.send("DELETE", f"/devices/{old}")
    user.add_device()
    assert user.send("POST", f"/devices/{old}/restore").status_code == 409


def test_another_user_cannot_touch_a_device(new_user):
    owner, other = new_user(), new_user()
    listed, removed = owner.add_device(model="M1"), owner.add_device(model="M2")
    owner.send("DELETE", f"/devices/{removed}")

    assert other.device_ids() == other.device_ids(archived=True) == []
    assert other.send("DELETE", f"/devices/{listed}").status_code == 404
    assert other.send("DELETE", f"/devices/{removed}", params={"forever": True}).status_code == 404
    assert other.send("POST", f"/devices/{removed}/restore").status_code == 404
    assert other.upload(pdf(), replaces=listed).status_code == 422
    assert (owner.device_ids(), owner.device_ids(archived=True)) == ([listed], [removed])
