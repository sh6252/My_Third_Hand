"""API server for the appliance assistant.

Usage: python -m uvicorn main:app --app-dir app
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock, Thread
from typing import Annotated, Literal

from fastapi import FastAPI, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints

from answer import SAFETY, Busy, find_answer, openai_client
from code_version import code_version
from embed_chunks import embed_pieces, embed_whole, gemini_client, is_daily_limit
from load_chunks import connect, get_user, read_chunks, replace_chunks

USER_EMAIL = "demo@example.com"          # one fixed user until there is a login
MAX_QUESTION = 500
MAX_REPLY = 2000
MAX_TURNS = 5
BAD_QUESTION = f"כדאי לכתוב שאלה, עד {MAX_QUESTION} תווים."
BAD_HISTORY = "לא ניתן להמשיך את השיחה הזו, כדאי לכתוב את השאלה מחדש."
EXTRACT = Path(__file__).resolve().parent.parent / "Sources" / "extract.py"
EXTRACT_TIMEOUT = 30 * 60                # seconds; a long scanned manual is slow to read
MAX_PDF_MB = 50
BAD_DEVICE = "כדאי לצרף קובץ PDF ולמלא סוג מכשיר ודגם, עד 100 תווים בכל שדה."
BAD_PDF = f"הקובץ צריך להיות PDF, עד {MAX_PDF_MB} מגה."
NAME_NEEDED = "כבר יש מכשיר מאותו סוג ודגם. כדאי לתת למכשיר החדש שם, למשל לפי המקום שלו בבית."
NAME_TAKEN = "כבר יש מכשיר מאותו סוג בשם הזה. כדאי לבחור שם אחר."
BAD_OLD_DEVICE = "המכשיר הישן לא נמצא. כדאי לרענן את הדף ולנסות שוב."
NO_DEVICE = "המכשיר לא נמצא. כדאי לרענן את הדף ולנסות שוב."
STILL_READING = "עדיין קוראים את החוברת הזו. אפשר להסיר את המכשיר כשהקריאה תסתיים."
RESTORE_TAKEN = ("כבר יש ברשימה מכשיר מאותו סוג בשם הזה. "
                 "כדי להחזיר את המכשיר הזה, צריך קודם להסיר את זה שברשימה.")
STATUS_MESSAGES = {
    "processing": "קוראים את החוברת. זה יכול לקחת כמה דקות.",
    "failed": "לא הצלחנו לקלוט את החוברת. כדאי לבדוק את הקובץ ולהעלות אותו שוב.",
    "daily_limit": "המכסה היומית נגמרה. כדאי להעלות את החוברת שוב מחר.",
}
BUSY = "יש עומס כרגע, כדאי לנסות שוב בעוד דקה."
DAILY_LIMIT = "המכסה היומית נגמרה, כדאי לנסות שוב מחר."
FAILED = "יש תקלה כרגע, כדאי לנסות שוב מאוחר יותר."

VERSION = code_version()                 # of the code that this server runs

log = logging.getLogger("uvicorn.error")


class Device(BaseModel):
    id: int
    type: str
    model: str
    nickname: str | None
    status: Literal["processing", "ready", "failed", "daily_limit"]
    message: str | None                  # explains any status except "ready"


UserText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION)]


class Turn(BaseModel):
    question: UserText
    reply: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_REPLY)]


ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
OptionalText = Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)]


class Question(BaseModel):
    question: UserText
    # The last turns of the conversation, oldest first.
    history: list[Turn] = Field(default=[], max_length=MAX_TURNS)


class Source(BaseModel):
    device: str                          # with a name when there are several of the same type
    page: int


class Answer(BaseModel):
    type: Literal["answer", "clarify", "not_found"]
    text: str
    sources: list[Source]
    safety: str | None                   # a warning to show next to the answer


class Problem(BaseModel):
    message: str
    safety: str | None = None


@asynccontextmanager
async def lifespan(app):
    # A missing key or a closed database stops the server here, not at the first question.
    with connect() as conn:
        # Work that was cut off when the server stopped will never finish.
        conn.execute("UPDATE devices SET status = 'failed' WHERE status = 'processing' "
                     "AND user_id = (SELECT id FROM users WHERE email = %s)", (USER_EMAIL,))
    app.state.openai = openai_client()
    app.state.gemini = gemini_client()
    yield


app = FastAPI(title="היד השלישית שלי", lifespan=lifespan)


def problem(status, message, safety=None):
    return JSONResponse(Problem(message=message, safety=safety).model_dump(), status)


def failed(error):
    # Only the type: the full message can include part of a key.
    log.error("request failed: %s", type(error).__name__)
    return problem(500, FAILED)


@app.exception_handler(RequestValidationError)
async def bad_request(request, error):
    if request.url.path == "/devices":
        return problem(422, BAD_DEVICE)
    if request.url.path.startswith("/devices/"):
        return problem(404, NO_DEVICE)
    in_history = any("history" in e["loc"] for e in error.errors())
    return problem(422, BAD_HISTORY if in_history else BAD_QUESTION)


@app.get("/version")
def version():
    return {"version": VERSION}


@app.get("/devices", response_model=list[Device], responses={500: {"model": Problem}})
def devices(archived: bool = False):
    """List the devices, or with archived=true the ones that were removed and can be restored."""
    try:
        with connect() as conn:
            rows = conn.execute(
                "SELECT d.id, d.type, d.model, d.nickname, d.status FROM devices d "
                "JOIN users u ON u.id = d.user_id "
                "WHERE u.email = %s AND d.archived = %s ORDER BY d.id", (USER_EMAIL, archived)
            ).fetchall()
    except Exception as error:
        return failed(error)
    return [as_device(*row) for row in rows]


def as_device(number, kind, model, nickname, status):
    return Device(id=number, type=kind, model=model, nickname=nickname, status=status,
                  message=STATUS_MESSAGES.get(status))


def name_problem(cur, user_id, kind, model, nickname, replaces):
    """Return a message when the new device could not be told apart from another one."""
    def plain(text):
        return " ".join(text.split()).casefold()

    # Hidden and failed devices do not count, and neither does the one that is replaced.
    others = cur.execute(
        "SELECT model, nickname FROM devices WHERE user_id = %s AND type = %s AND NOT archived "
        "AND status IN ('ready', 'processing') AND id IS DISTINCT FROM %s",
        (user_id, kind, replaces)).fetchall()
    if not nickname and plain(model) in {plain(other) for other, _ in others}:
        return NAME_NEEDED
    if plain(nickname or model) in {plain(name or other) for other, name in others}:
        return NAME_TAKEN
    return None


@app.post("/devices", response_model=Device, status_code=202,
          responses={code: {"model": Problem} for code in (422, 500)})
def add_device(request: Request, file: UploadFile, type: Annotated[ShortText, Form()],
               model: Annotated[ShortText, Form()], nickname: Annotated[OptionalText, Form()] = "",
               replaces: Annotated[int | None, Form()] = None):
    """Start reading a manual. replaces: the old device to hide when the new one is ready."""
    if file.size > MAX_PDF_MB * 1024 * 1024 or file.file.read(5) != b"%PDF-":
        return problem(422, BAD_PDF)
    file.file.seek(0)
    folder = Path(tempfile.mkdtemp(prefix="third_hand_"))
    try:
        with open(folder / "manual.pdf", "wb") as target:
            shutil.copyfileobj(file.file, target)
        with connect() as conn, conn.cursor() as cur:
            user_id = get_user(cur, USER_EMAIL)
            if replaces is not None and not cur.execute(
                    "SELECT 1 FROM devices WHERE id = %s AND user_id = %s AND NOT archived",
                    (replaces, user_id)).fetchone():
                shutil.rmtree(folder, ignore_errors=True)
                return problem(422, BAD_OLD_DEVICE)
            if message := name_problem(cur, user_id, type, model, nickname, replaces):
                shutil.rmtree(folder, ignore_errors=True)
                return problem(422, message)
            # Uploading again after a failure replaces the failed device.
            cur.execute("DELETE FROM devices WHERE user_id = %s AND type = %s AND model = %s "
                        "AND status IN ('failed', 'daily_limit')", (user_id, type, model))
            row = cur.execute(
                "INSERT INTO devices (user_id, type, model, nickname, status) "
                "VALUES (%s, %s, %s, %s, 'processing') RETURNING id, type, model, nickname, status",
                (user_id, type, model, nickname or None)).fetchone()
    except Exception as error:
        shutil.rmtree(folder, ignore_errors=True)
        return failed(error)
    # A daemon thread, so closing the server does not wait for a long manual.
    Thread(target=read_manual, daemon=True,
           args=(request.app.state.gemini, row[0], type, model, folder, replaces)).start()
    return as_device(*row)


@app.delete("/devices/{device_id}", status_code=204, response_class=Response,
            responses={code: {"model": Problem} for code in (404, 409, 500)})
def remove_device(device_id: int, forever: bool = False):
    """Hide a device, so it can be restored. A failed one has no chunks and is deleted.

    forever: delete a device that was already removed, with its chunks. It cannot be restored.
    """
    try:
        with connect() as conn:
            row = conn.execute(
                "SELECT status FROM devices WHERE id = %s AND archived = %s "
                "AND user_id = (SELECT id FROM users WHERE email = %s) FOR UPDATE",
                (device_id, forever, USER_EMAIL)).fetchone()
            if row is None:
                return problem(404, NO_DEVICE)
            if row[0] == "processing":
                return problem(409, STILL_READING)
            if row[0] == "ready" and not forever:
                conn.execute("UPDATE devices SET archived = TRUE WHERE id = %s", (device_id,))
            else:
                conn.execute("DELETE FROM devices WHERE id = %s", (device_id,))
    except Exception as error:
        return failed(error)
    return Response(status_code=204)


@app.post("/devices/{device_id}/restore", response_model=Device,
          responses={code: {"model": Problem} for code in (404, 409, 500)})
def restore_device(device_id: int):
    """Return a removed device to the list. Its chunks were kept, so nothing is read again."""
    try:
        with connect() as conn, conn.cursor() as cur:
            user_id = get_user(cur, USER_EMAIL)
            row = cur.execute(
                "SELECT id, type, model, nickname, status FROM devices "
                "WHERE id = %s AND user_id = %s AND archived FOR UPDATE",
                (device_id, user_id)).fetchone()
            if row is None:
                return problem(404, NO_DEVICE)
            _, kind, model, nickname, _ = row
            if name_problem(cur, user_id, kind, model, nickname, None):
                return problem(409, RESTORE_TAKEN)
            cur.execute("UPDATE devices SET archived = FALSE WHERE id = %s", (device_id,))
    except Exception as error:
        return failed(error)
    return as_device(*row)


one_manual_at_a_time = Lock()


def read_manual(gemini, device_id, kind, model, folder, replaces):
    """Turn an uploaded PDF into searchable chunks, then mark the device as ready."""
    with one_manual_at_a_time:
        try:
            # A separate process: a damaged file cannot stop the server.
            subprocess.run(
                [sys.executable, str(EXTRACT), "manual.pdf", f"--device={kind}", f"--model={model}"],
                cwd=folder, env={**os.environ, "PYTHONUTF8": "1"}, timeout=EXTRACT_TIMEOUT,
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            chunks = read_chunks(folder / "chunks_manual.jsonl")
            with connect() as conn:
                with conn.cursor() as cur:
                    replace_chunks(cur, device_id, chunks)
                conn.commit()
                embed_whole(gemini, conn)
                embed_pieces(gemini, conn)
                conn.execute("UPDATE devices SET status = 'ready' WHERE id = %s", (device_id,))
                # Hidden, not deleted, and only now that the new manual works.
                conn.execute("UPDATE devices SET archived = TRUE WHERE id = %s", (replaces,))
        except (Exception, SystemExit) as error:
            log.error("reading a manual failed: %s", type(error).__name__)
            status = "daily_limit" if is_daily_limit(error) else "failed"
            with connect() as conn:
                conn.execute("DELETE FROM chunks WHERE device_id = %s", (device_id,))
                conn.execute("UPDATE devices SET status = %s WHERE id = %s", (status, device_id))
        finally:
            shutil.rmtree(folder, ignore_errors=True)


@app.post("/questions", response_model=Answer,
          responses={code: {"model": Problem} for code in (422, 500, 503)})
def ask(body: Question, request: Request):
    state = request.app.state
    try:
        with connect() as conn:
            kind, text, pages, danger, _ = find_answer(
                state.openai, state.gemini, conn, USER_EMAIL, body.question, wait=False,
                history=[(turn.question, turn.reply) for turn in body.history])
    except Busy as error:
        return problem(503, DAILY_LIMIT if error.daily else BUSY, SAFETY if error.danger else None)
    except Exception as error:
        return failed(error)
    return Answer(type=kind, text=text, safety=SAFETY if danger else None,
                  sources=[Source(device=device, page=page) for device, page in pages])
