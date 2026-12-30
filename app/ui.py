"""Chat page for the appliance assistant. The API server (main.py) must be running.

Usage: python -m streamlit run app/ui.py
"""
import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
MAX_QUESTION = 500                       # same limits as the server
MAX_TURNS = 3
TIMEOUT = httpx.Timeout(120, connect=5)
SERVER_OFF = "השרת לא פועל. כדאי להפעיל אותו ולנסות שוב."
FAILED = "יש תקלה כרגע, כדאי לנסות שוב מאוחר יותר."

# Only the texts are right to left: turning the whole page breaks Streamlit's side panel.
STYLE = """
<style>
[data-testid="stMarkdownContainer"], [data-testid="stHeading"],
[data-testid="stCaptionContainer"], [data-testid="stChatInput"] textarea {
    direction: rtl;
    text-align: right;
}
[data-testid="stChatMessage"], [data-testid="stAlertContainer"] { direction: rtl; }
[data-testid="stMarkdownContainer"] :is(ol, ul) { padding: 0 1.5rem 0 0; }
[data-testid="stMarkdownContainer"] li { margin: 0; padding: 0; text-align: right; }
</style>
"""


def call(method, path, **options):
    # trust_env=False: a proxy setting must not catch calls to this computer.
    with httpx.Client(base_url=API_URL, timeout=TIMEOUT, trust_env=False) as client:
        return client.request(method, path, **options)


def ask(question, history):
    """Return the reply as a message to show. Its type is "error" when there is no answer."""
    try:
        response = call("POST", "/questions", json={"question": question, "history": history})
        data = response.json()
    except httpx.ConnectError:
        return {"type": "error", "text": SERVER_OFF}
    except (httpx.HTTPError, ValueError):
        return {"type": "error", "text": FAILED}
    if response.status_code != 200:
        return {"type": "error", "text": data.get("message", FAILED), "safety": data.get("safety")}
    return data


def next_history(history, question, reply):
    """Keep the conversation only while the assistant is asking clarifying questions."""
    if reply["type"] == "error":
        return history                   # so the user can send the same message again
    if reply["type"] != "clarify":
        return []
    turns = [*history, {"question": question, "reply": reply["text"]}]
    # The first turn holds the original question, so it always stays.
    return turns if len(turns) <= MAX_TURNS else [turns[0], *turns[-(MAX_TURNS - 1):]]


def as_markdown(text):
    return text.replace("$", "\\$").replace("\n", "  \n")    # keep the line breaks


def show(message):
    with st.chat_message(message["role"]):
        if message.get("safety"):
            st.error(message["safety"], icon="⚠️")
        if message.get("type") == "error":
            st.warning(message["text"])
        else:
            st.markdown(as_markdown(message["text"]))
        if message.get("sources"):
            st.caption("מקור: " + ", ".join(
                f"חוברת ה{s['device']}, עמ' {s['page']}" for s in message["sources"]))


def show_devices():
    st.header("המכשירים שלי")
    try:
        response = call("GET", "/devices")
        response.raise_for_status()
        devices = response.json()
    except httpx.ConnectError:
        st.warning(SERVER_OFF)
        return
    except (httpx.HTTPError, ValueError):
        st.warning(FAILED)
        return
    for device in devices:
        st.markdown(f"**{device['nickname'] or device['type']}**  \n{device['model']}")


st.set_page_config(page_title="היד השלישית שלי", page_icon="🔧")
st.html(STYLE)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("history", [])

with st.sidebar:
    if st.button("שיחה חדשה", use_container_width=True):
        st.session_state.messages, st.session_state.history = [], []
    show_devices()

st.title("היד השלישית שלי")
st.markdown("שאלות על תקלות במכשירי הבית, עם תשובות מתוך חוברות ההוראות.")
for item in st.session_state.messages:
    show(item)

if typed := st.chat_input("מה קרה למכשיר?", max_chars=MAX_QUESTION):
    asked = {"role": "user", "text": typed}
    st.session_state.messages.append(asked)
    show(asked)
    with st.spinner("מחפש בחוברות..."):
        answer = ask(typed, st.session_state.history)
    st.session_state.history = next_history(st.session_state.history, typed, answer)
    answer = {**answer, "role": "assistant"}
    st.session_state.messages.append(answer)
    show(answer)
