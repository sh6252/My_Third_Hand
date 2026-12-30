"""Chat page for the appliance assistant. The API server (main.py) must be running.

Usage: python -m streamlit run app/ui.py
"""
import os
import uuid

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
MAX_QUESTION = 500                       # same limits as the server
MAX_REPLY = 2000
MAX_TURNS = 5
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
    """Add the turn and keep the last ones. An error is not part of the conversation."""
    if reply["type"] == "error":
        return history
    return [*history, {"question": question, "reply": reply["text"][:MAX_REPLY]}][-MAX_TURNS:]


@st.cache_resource(max_entries=100, show_spinner=False)
def saved_chat(chat_id):
    """Return the same chat after a page refresh. It is lost when Streamlit stops."""
    return {"messages": [], "history": []}


def new_chat():
    st.query_params["chat"] = uuid.uuid4().hex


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
if "chat" not in st.query_params:        # the address keeps the chat's id
    new_chat()

with st.sidebar:
    st.button("שיחה חדשה", use_container_width=True, on_click=new_chat)
    show_devices()
chat = saved_chat(st.query_params["chat"])

st.title("היד השלישית שלי")
st.markdown("שאלות על תקלות במכשירי הבית, עם תשובות מתוך חוברות ההוראות.")
for item in chat["messages"]:
    show(item)

if typed := st.chat_input("מה קרה למכשיר?", max_chars=MAX_QUESTION):
    asked = {"role": "user", "text": typed}
    chat["messages"].append(asked)
    show(asked)
    with st.spinner("מחפש בחוברות..."):
        answer = ask(typed, chat["history"])
    chat["history"] = next_history(chat["history"], typed, answer)
    answer = {**answer, "role": "assistant"}
    chat["messages"].append(answer)
    show(answer)
