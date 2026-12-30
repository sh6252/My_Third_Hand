"""API server for the appliance assistant.

Usage: python -m uvicorn main:app --app-dir app
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints

from answer import SAFETY, Busy, find_answer, openai_client
from embed_chunks import gemini_client
from load_chunks import connect

USER_EMAIL = "demo@example.com"          # one fixed user until there is a login
MAX_QUESTION = 500
BAD_QUESTION = f"כדאי לכתוב שאלה, עד {MAX_QUESTION} תווים."
BUSY = "יש עומס כרגע, כדאי לנסות שוב בעוד דקה."
FAILED = "יש תקלה כרגע, כדאי לנסות שוב מאוחר יותר."

log = logging.getLogger("uvicorn.error")


class Device(BaseModel):
    id: int
    type: str
    model: str
    nickname: str | None


class Question(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION)]


class Source(BaseModel):
    device: str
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
    connect().close()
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
    return problem(422, BAD_QUESTION)


@app.get("/devices", response_model=list[Device], responses={500: {"model": Problem}})
def devices():
    try:
        with connect() as conn:
            rows = conn.execute(
                "SELECT d.id, d.type, d.model, d.nickname FROM devices d "
                "JOIN users u ON u.id = d.user_id "
                "WHERE u.email = %s AND NOT d.archived ORDER BY d.id", (USER_EMAIL,)
            ).fetchall()
    except Exception as error:
        return failed(error)
    return [Device(id=i, type=t, model=m, nickname=n) for i, t, m, n in rows]


@app.post("/questions", response_model=Answer,
          responses={code: {"model": Problem} for code in (422, 500, 503)})
def ask(body: Question, request: Request):
    state = request.app.state
    try:
        with connect() as conn:
            kind, text, pages, danger, _ = find_answer(
                state.openai, state.gemini, conn, USER_EMAIL, body.question, wait=False)
    except Busy as error:
        return problem(503, BUSY, SAFETY if error.danger else None)
    except Exception as error:
        return failed(error)
    return Answer(type=kind, text=text, safety=SAFETY if danger else None,
                  sources=[Source(device=device, page=page) for device, page in pages])
