"""Chat page for the appliance assistant. The API server (main.py) must be running.

Usage: python -m streamlit run app/ui.py
"""
import base64
import io
import os
import uuid
from pathlib import Path

import httpx
import streamlit as st
from PIL import Image

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
MAX_QUESTION = 500                       # same limits as the server
MAX_REPLY = 2000
MAX_TURNS = 5
LOGO_FILE = Path(__file__).with_name("Logo.png")
USER_AVATAR = ":material/person:"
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

/* The devices panel: a rounded card. Its colors are in .streamlit/config.toml. */
[data-testid="stSidebar"] { background: #ffffff; border: none !important; }
[data-testid="stSidebarResizeHandle"] { background: none !important; }
[data-testid="stSidebarContent"] {
    background: #4ccbc0;
    border-radius: 28px;
    margin: 1rem 0 1rem 1rem;
    height: calc(100% - 2rem);
    width: calc(100% - 1rem);
}
[data-testid="stSidebar"] button[kind="secondary"] { background: #ffffff; border-radius: 12px; }

[data-testid="stChatInput"] > div { border-radius: 24px; }
[data-testid="stChatMessage"] { background: transparent; padding: 0.5rem 0; }
[data-testid="stChatMessageAvatarCustom"] { background: #fe9431; color: #ffffff; }

.welcome { direction: rtl; text-align: center; padding-top: 6vh; }
.welcome img { height: 150px; }
.welcome :is(h1, h2, p) { margin: 0; line-height: 1.4; }
.welcome h1 { font-size: 2.4rem; color: #30aba4; padding: 0.5rem 0 0; }
.welcome h1 span { color: #fe9431; }
.welcome h2 { font-size: 1.5rem; font-weight: 400; color: #30aba4; padding: 0; }
.welcome p { font-size: 1.1rem; color: #555555; }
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


@st.cache_resource(show_spinner=False)
def logo():
    """Return the logo without its empty margins, small enough for a web page."""
    image = Image.open(LOGO_FILE).convert("RGBA")
    visible = image.getchannel("A").point(lambda alpha: 255 if alpha > 20 else 0)
    image = image.crop(visible.getbbox())
    side = max(image.size)
    square = Image.new("RGBA", (side, side))
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return square.resize((400, 400))


def show_welcome():
    data = io.BytesIO()
    logo().save(data, "PNG")
    source = base64.b64encode(data.getvalue()).decode()
    # One element, so the first question replaces all of it at once.
    st.html(f"""
        <div class="welcome">
            <img src="data:image/png;base64,{source}" alt="">
            <h1>היד השלישית <span>שלי</span></h1>
            <h2>העוזרת החכמה של הבית</h2>
            <p>לא מתקנת במקומך, אבל תמיד יודעת למצוא את התשובה</p>
        </div>
    """)


def as_markdown(text):
    return text.replace("$", "\\$").replace("\n", "  \n")    # keep the line breaks


def show(message):
    avatar = USER_AVATAR if message["role"] == "user" else logo()
    with st.chat_message(message["role"], avatar=avatar):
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


st.set_page_config(page_title="היד השלישית שלי", page_icon=logo())
st.html(STYLE)
if "chat" not in st.query_params:        # the address keeps the chat's id
    new_chat()

with st.sidebar:
    show_devices()
    st.button("שיחה חדשה", use_container_width=True, on_click=new_chat)
chat = saved_chat(st.query_params["chat"])

typed = st.chat_input("מה תרצה לשאול?", max_chars=MAX_QUESTION)
if not chat["messages"] and not typed:
    show_welcome()
for item in chat["messages"]:
    show(item)

if typed:
    asked = {"role": "user", "text": typed}
    chat["messages"].append(asked)
    show(asked)
    with st.spinner("מחפש בחוברות..."):
        answer = ask(typed, chat["history"])
    chat["history"] = next_history(chat["history"], typed, answer)
    answer = {**answer, "role": "assistant"}
    chat["messages"].append(answer)
    show(answer)
