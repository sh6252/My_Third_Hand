"""Chat page for the appliance assistant. The API server (backend/main.py) must be running.

Usage: python -m streamlit run frontend/page.py
"""
import base64
import io
import json
import os
import re
import uuid
from pathlib import Path

import httpx
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from backend.code_version import code_version

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
MAX_QUESTION = 500                       # same limits as the server
MAX_REPLY = 2000
MAX_TURNS = 5
SHORT_QUOTE = 120                        # characters of a quoted message that are shown
DONT_KNOW = "לא יודעת"
LOGO_FILE = Path(__file__).with_name("Logo.png")
USER_AVATAR = ":material/person:"       # until a profile picture is uploaded
UPLOADS = Path(__file__).resolve().parent.parent / "uploads"
COOKIE = "third_hand_session"            # saved by page.py
MIN_PASSWORD = 8                         # same limits as the server
MAX_PASSWORD = 128
DEVICE_TYPES = ["מקרר", "מקפיא", "תנור", "כיריים", "מיקרוגל", "מדיח כלים", "מכונת כביסה",
                "מייבש כביסה", "מיקסר", "מזגן", "שואב אבק"]    # suggestions; any type is allowed
MAX_PDF_MB = 50                          # same limits as the server
MAX_FIELD = 100
# Shown one after the other while waiting. The last one stays.
THINKING = ["מחפש בחוברות...", "קורא את העמודים המתאימים...", "בודק את הפרטים...",
            "מנסח תשובה...", "עוד רגע..."]
THINKING_SECONDS = 2.5
REFRESH_SECONDS = 5                      # while a manual is being read
MAX_PICTURE_MB = 10
MAX_PICTURE_PIXELS = 50_000_000
BAD_PICTURE = "לא ניתן לקרוא את הקובץ הזה. כדאי לבחור תמונת PNG או JPG אחרת."
TIMEOUT = httpx.Timeout(120, connect=5)
SERVER_OFF = "השרת לא פועל. כדאי להפעיל אותו ולנסות שוב."
SERVER_OLD = "השרת מריץ גרסה ישנה. כדאי לסגור אותו ולהפעיל מחדש."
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

/* The panel title on the right and the plus button on the left. */
.st-key-devices_title { direction: rtl; justify-content: space-between; flex-wrap: nowrap; }
[data-testid="stForm"] :is(input, label) { direction: rtl; text-align: right; }

/* A device's name on the right and its remove button on the left. */
[class*="st-key-confirm_"] { direction: rtl; }
[class*="st-key-device_"] { direction: rtl; justify-content: space-between; flex-wrap: nowrap; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #12403d; opacity: 1; }
[data-testid="stDialog"] [data-testid="stText"] { direction: ltr; text-align: right; }
[data-testid="stDialog"] :is(input, label) { direction: rtl; text-align: right; }
[data-testid="InputInstructions"] { display: none; }     /* an English hint that covers the text */

/* The last buttons stay at the bottom of the panel. */
[data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"],
[data-testid="stSidebarUserContent"] > div { display: flex; flex-direction: column; }
[data-testid="stSidebarUserContent"] { padding-bottom: 1.5rem; }
[data-testid="stSidebarUserContent"], [data-testid="stSidebarUserContent"] > div,
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] { flex: 1 0 auto; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"]
    > :has(.st-key-panel_bottom) { margin-top: auto; }

[data-testid="stDialog"] [role="dialog"] { direction: rtl; border-radius: 28px; }

/* The upload box has English texts that cannot be changed, so only its button is shown. */
[data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
[data-testid="stFileUploaderDropzone"] { justify-content: center; }
[data-testid="stFileUploaderDropzone"] button { font-size: 0; }
[data-testid="stFileUploaderDropzone"] button * { display: none; }
[data-testid="stFileUploaderDropzone"] button::after { content: "בחירת קובץ"; font-size: 1rem; }

[data-testid="stChatInput"] > div { border-radius: 24px; }

/* A question on the right and an answer on the left, each in a thin gray frame. */
[data-testid="stChatMessage"] { background: transparent; padding: 0.25rem 0; width: 100%; }
[class*="st-key-assistant_"] [data-testid="stChatMessage"] { direction: ltr; }
[data-testid="stChatMessageContent"] {
    flex: 0 1 auto; width: fit-content; max-width: 80%; margin: 0;
    padding: 0.6rem 1rem; border: 1px solid #d5d5d5; border-radius: 18px;
}

/* A quoted message, and the small quote button under every message. */
blockquote {
    margin: 0 0 0.4rem !important; padding: 0 0.6rem 0 0 !important;
    border-left: none !important; border-right: 3px solid #30aba4; color: #666666;
}
[class*="st-key-quote_"] button { min-height: 0; padding: 0 0.5rem; color: #767676; }
[class*="st-key-quote_"] button p { font-size: 0.8rem; }
[class*="_actions"] { direction: rtl; padding: 0 2.5rem; margin: -0.9rem 0 -0.5rem; }
.st-key-quoted { direction: rtl; flex-wrap: nowrap; }
.st-key-quoted blockquote { margin: 0 !important; }
[class*="st-key-options_"] { direction: rtl; }

.thinking { display: grid; direction: rtl; text-align: right; color: #555555; }
.thinking span {
    grid-area: 1 / 1; opacity: 0;
    animation: thinking THINKING_SECONDSs var(--start) both;
}
.thinking span:last-child { animation-name: thinking-last; }
@keyframes thinking { 0%, 100% { opacity: 0; } 6%, 94% { opacity: 1; } }
@keyframes thinking-last { 0% { opacity: 0; } 6%, 100% { opacity: 1; } }
[data-testid="stChatMessageAvatarCustom"] { background: #fe9431; color: #ffffff; }

/* The profile picture: a round button at the top right. */
.st-key-profile { position: fixed; top: 0.75rem; right: 1rem; z-index: 999991; width: auto; }
.st-key-profile button {
    width: 3rem; height: 3rem; min-height: 0; padding: 0; overflow: hidden;
    border: 2px solid #30aba4; border-radius: 50%; background: #fe9431 center / cover;
    color: #ffffff;
}
.st-key-profile button:is(:hover, :focus-visible, [aria-expanded="true"]) {
    border-color: #fe9431; background-color: #fe9431; color: #ffffff;
}
.st-key-profile button div[aria-hidden="true"] { display: none; }     /* the arrow */
/* The window that opens under the picture. */
[data-testid="stPopoverBody"] { direction: rtl; border-radius: 20px; width: 19rem; min-width: 0; }
[data-testid="stPopoverBody"] [data-testid="stText"] {
    direction: ltr; text-align: right; overflow-wrap: anywhere;
}
/* The name is only for screen readers. */
.st-key-profile button [data-testid="stMarkdownContainer"] { position: absolute; opacity: 0; }
[data-testid="stToolbar"] { margin-right: 4rem; }   /* room for the picture */
[data-testid="stChatMessageAvatarCustom"] { border-radius: 50%; }

.welcome { direction: rtl; text-align: center; padding-top: 6vh; }
/* Miriam comes with Windows. Other computers use the next font in the list. */
.welcome :is(h1, h2, p) { font-family: Miriam, "Miriam Libre", "Varela Round", sans-serif; }
.welcome img { height: 150px; }
.welcome :is(h1, h2, p) { margin: 0; line-height: 1.4; }
.welcome h1 { font-size: 2.4rem; color: #30aba4; padding: 0.5rem 0 0; }
.welcome h1 span { color: #fe9431; }
.welcome h2 { font-size: 1.5rem; font-weight: 600; color: #30aba4; padding: 0; }
.welcome p { font-size: 1.1rem; font-weight: 600; color: #555555; }
</style>
""".replace("THINKING_SECONDS", str(THINKING_SECONDS))


class OldServer(Exception):
    """The server started before its code was last changed."""


def start_login(token, user):
    st.session_state.token, st.session_state.user = token, user
    st.session_state.new_cookie = token


def forget_login():
    st.session_state.clear()             # nothing of this user stays for the next one
    st.session_state.token = None        # not read again from the cookie
    st.session_state.new_cookie = ""


def update_cookie():
    """Ask the browser to save the login, or to delete it. page.py answers this address."""
    token = st.session_state.pop("new_cookie", None)
    if token is None:
        st.empty()                       # keeps the place, or an open profile window would close
        return
    options = {"method": "POST" if token else "DELETE", "headers": {"X-Third-Hand": "1"}}
    if token:
        options["body"] = token
    st.html(f"<script>fetch('/session', {json.dumps(options)})</script>",
            unsafe_allow_javascript=True)


def call(method, path, **options):
    token = st.session_state.get("token")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    # trust_env=False: a proxy setting must not catch calls to this computer.
    with httpx.Client(base_url=API_URL, timeout=TIMEOUT, trust_env=False) as client:
        # Checked first, so an old server does not start any work. It may not know this address.
        version = client.get("/version")
        if version.status_code == 404 or (
                version.is_success and version.json().get("version") != code_version()):
            raise OldServer
        response = client.request(method, path, headers=headers, **options)
    if response.status_code == 401 and token:       # the login ended
        forget_login()
        st.rerun()
    return response


def ask(question, history, quote):
    """Return the reply as a message to show. Its type is "error" when there is no answer."""
    try:
        response = call("POST", "/questions", json={
            "question": question, "history": history, "quote": quote})
        data = response.json()
    except httpx.ConnectError:
        return {"type": "error", "text": SERVER_OFF}
    except OldServer:
        return {"type": "error", "text": SERVER_OLD}
    except (httpx.HTTPError, ValueError):
        return {"type": "error", "text": FAILED}
    if response.status_code != 200:
        return {"type": "error", "text": data.get("message", FAILED), "safety": data.get("safety")}
    return data


def next_history(history, question, reply, quote):
    """Add the turn and keep the last ones. An error is not part of the conversation."""
    if reply["type"] == "error":
        return history
    turn = {"question": question, "reply": reply["text"][:MAX_REPLY], "quote": quote}
    return [*history, turn][-MAX_TURNS:]


@st.cache_resource(max_entries=100, show_spinner=False)
def saved_chat(user_id, chat_id):
    """Return the same chat after a page refresh. It is lost when Streamlit stops."""
    return {"messages": [], "history": []}


def new_chat():
    st.session_state.pop("quote", None)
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


def profile_file():
    return UPLOADS / f"profile_{st.session_state.user['id']}.png"


def profile_picture():
    """Return the uploaded picture, or a simple icon when there is none."""
    try:
        with Image.open(profile_file()) as image:
            return image.copy()
    except OSError:
        return USER_AVATAR


def save_picture(uploaded):
    """Save the uploaded picture as a small circle. Return False if it cannot be read."""
    try:
        with Image.open(uploaded, formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > MAX_PICTURE_PIXELS:
                return False
            image = ImageOps.exif_transpose(image).convert("RGBA")
        small = ImageOps.fit(image, (256, 256))
        circle = Image.new("L", small.size)
        ImageDraw.Draw(circle).ellipse((0, 0, 255, 255), fill=255)
        small.putalpha(circle)
        UPLOADS.mkdir(exist_ok=True)
        # Replace only when the new file is complete, so a failure keeps the old picture.
        temporary = profile_file().with_suffix(".tmp")
        small.save(temporary, "PNG")                    # a new file, without camera details
        temporary.replace(profile_file())
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return False
    return True


def show_account():
    """The content of the small window under the profile picture."""
    with st.container(gap=None):
        st.caption("נכנסת עם האימייל")
        st.text(st.session_state.user["email"])         # markdown would turn it into a link
    exists = profile_file().exists()
    # A new key after every change closes this part and empties the upload box.
    changes = st.session_state.setdefault("picture_changes", 0)
    with st.expander("החלפה או הסרה של התמונה" if exists else "הוספת תמונה",
                     key=f"picture_{changes}"):
        uploaded = st.file_uploader(
            f"PNG או JPG, עד {MAX_PICTURE_MB} מגה", type=["png", "jpg", "jpeg"],
            max_upload_size=MAX_PICTURE_MB, key=f"picture_file_{changes}")
        changed = bool(uploaded) and save_picture(uploaded)
        if uploaded and not changed:
            st.warning(BAD_PICTURE)
        if exists and st.button("הסרת התמונה", width="stretch"):
            profile_file().unlink(missing_ok=True)
            changed = True
    if changed:
        st.session_state.picture_changes += 1
        st.rerun()
    if st.button("התנתקות", icon=":material/logout:", width="stretch", key="log_out"):
        log_out()
        st.rerun()


def as_address(image):
    """Return the picture as text that can be used as an address inside the page."""
    data = io.BytesIO()
    image.save(data, "PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


def show_profile_button():
    picture = profile_picture()
    icon = USER_AVATAR if picture == USER_AVATAR else None
    with st.container(key="profile"):
        with st.popover("החשבון שלי", icon=icon):
            show_account()
        # After the button: an element that comes and goes before it would close the window.
        if icon is None:
            st.html(f"<style>.st-key-profile button "
                    f"{{ background-image: url({as_address(picture)}); }}</style>")


def show_welcome():
    # One element, so the first question replaces all of it at once.
    st.html(f"""
        <div class="welcome">
            <img src="{as_address(logo())}" alt="">
            <h1>היד השלישית <span>שלי</span></h1>
            <h2>העוזרת החכמה של הבית</h2>
            <p>לא מתקנת במקומך, אבל תמיד יודעת למצוא את התשובה</p>
        </div>
    """)


def sign_in(path, email, password):
    """Log in or register. Return a message to show when it did not work."""
    try:
        response = call("POST", path, json={"email": email, "password": password})
        data = response.json()
    except httpx.ConnectError:
        return SERVER_OFF
    except OldServer:
        return SERVER_OLD
    except (httpx.HTTPError, ValueError):
        return FAILED
    if not response.is_success:
        return data.get("message", FAILED)
    start_login(data["token"], {"id": data["id"], "email": data["email"]})
    st.rerun()


def choose_form(new):
    st.session_state.registering = new


def show_login():
    new = st.session_state.get("registering", False)
    with st.container(horizontal_alignment="center"):
        with st.form("register" if new else "login", width=380):
            email = st.text_input("אימייל", max_chars=254, autocomplete="username")
            password = st.text_input(
                f"סיסמה, לפחות {MIN_PASSWORD} תווים" if new else "סיסמה", type="password",
                max_chars=MAX_PASSWORD, autocomplete="new-password" if new else "current-password")
            again = st.text_input("אותה סיסמה שוב", type="password", max_chars=MAX_PASSWORD,
                                  autocomplete="new-password") if new else password
            sent = st.form_submit_button("הרשמה" if new else "כניסה", type="primary",
                                         width="stretch")
            if sent:
                if not (email.strip() and password):
                    st.warning("כדאי למלא אימייל וסיסמה.")
                elif again != password:
                    st.warning("שתי הסיסמאות לא זהות.")
                else:
                    st.warning(sign_in("/register" if new else "/login", email, password))
        st.button("כבר יש חשבון? לכניסה" if new else "עוד אין חשבון? להרשמה", type="tertiary",
                  on_click=choose_form, args=(not new,))


def load_user():
    """Return a message to show when the user's details cannot be loaded."""
    try:
        response = call("GET", "/me")
        response.raise_for_status()
        st.session_state.user = response.json()
    except httpx.ConnectError:
        return SERVER_OFF
    except OldServer:
        return SERVER_OLD
    except (httpx.HTTPError, ValueError):
        return FAILED


def log_out():
    try:
        call("POST", "/logout")
    except (httpx.HTTPError, OldServer):
        pass                                            # this browser forgets it anyway
    forget_login()
    new_chat()


def as_markdown(text):
    return text.replace("$", "\\$").replace("\n", "  \n")    # keep the line breaks


def bubble(role, place):
    """A message frame: a question on the right, an answer on the left."""
    avatar = profile_picture() if role == "user" else logo()
    return st.container(key=f"{role}_{place}").chat_message(role, avatar=avatar)


def show_thinking():
    """Changing texts while the server works. They follow the clock, not the real steps."""
    texts = "".join(f'<span style="--start: {i * THINKING_SECONDS}s">{text}</span>'
                    for i, text in enumerate(THINKING))
    st.html(f'<div class="thinking" role="status">{texts}</div>')


def start_quote(text):
    st.session_state.quote = text[:MAX_REPLY]


def drop_quote():
    st.session_state.pop("quote", None)


def show_quote(text):
    short = " ".join(text.split())
    if len(short) > SHORT_QUOTE:
        short = short[:SHORT_QUOTE].rstrip() + "..."
    st.markdown("> " + as_plain(short))


def choose_option(chat, place, name):
    """Send the name as the user's reply. A second click does nothing."""
    if len(chat["messages"]) == place + 1:
        chat["messages"].append({"role": "user", "text": name})


def show_options(chat, place):
    """Buttons for the devices to choose from. They disappear once there is a newer message."""
    options = chat["messages"][place].get("options")
    if not options:
        return
    buttons = st.empty()                 # removed at once, not only when the next answer is ready
    if len(chat["messages"]) == place + 1:
        with buttons.container(key=f"options_{place}", horizontal=True):
            for number, name in enumerate([*options, DONT_KNOW]):
                st.button(as_plain(name), key=f"option_{place}_{number}", on_click=choose_option,
                          args=(chat, place, name))


def show(chat, place):
    message = chat["messages"][place]
    with bubble(message["role"], place):
        if message.get("quote"):
            show_quote(message["quote"])
        if message.get("safety"):
            st.error(message["safety"], icon="⚠️")
        if message.get("type") == "error":
            st.warning(message["text"])
        else:
            st.markdown(as_markdown(message["text"]))
        if message.get("sources"):
            st.caption("מקור: " + ", ".join(
                f"חוברת ה{as_plain(s['device'])}, עמ' {s['page']}" for s in message["sources"]))
        show_options(chat, place)
    if message.get("type") != "error":
        side = "left" if message["role"] == "user" else "right"     # swapped by direction: rtl
        with st.container(key=f"{message['role']}_{place}_actions", horizontal=True,
                          horizontal_alignment=side):
            st.button("ציטוט", icon=":material/reply:", type="tertiary", key=f"quote_{place}",
                      on_click=start_quote, args=(message["text"],))


def get_devices(archived=False):
    """Return the devices, or a message to show when they cannot be loaded."""
    try:
        response = call("GET", "/devices", params={"archived": archived})
        response.raise_for_status()
        return response.json(), None
    except httpx.ConnectError:
        return [], SERVER_OFF
    except OldServer:
        return [], SERVER_OLD
    except (httpx.HTTPError, ValueError):
        return [], FAILED


def as_plain(text):
    """Keep signs in a typed name from changing its style."""
    return re.sub(r"([\\`*_{}\[\]<>#$~:!|])", r"\\\1", text)


def change_devices(method, path, **options):
    """Return a message to show, or None when the server accepted the change."""
    try:
        response = call(method, path, **options)
        return None if response.is_success else response.json().get("message", FAILED)
    except httpx.ConnectError:
        return SERVER_OFF
    except OldServer:
        return SERVER_OLD
    except (httpx.HTTPError, ValueError):
        return FAILED


def show_name(device):
    name = as_plain(device["nickname"] or device["type"])
    kind = f"{as_plain(device['type'])} " if device["nickname"] else ""
    st.markdown(f"**{name}**  \n{kind}{as_plain(device['model'])}")


def show_device_list():
    # The page loads the devices once. Only a refresh of this list loads them again.
    devices, problem = st.session_state.pop("loaded_devices", None) or get_devices()
    if problem:
        st.warning(problem)
    elif not devices:
        st.markdown("עוד אין מכשירים. אפשר להוסיף בלחיצה על +")
    for device in devices:
        with st.container(key=f"device_{device['id']}", horizontal=True,
                          vertical_alignment="center"):
            show_name(device)
            if device["status"] != "processing" and st.button(
                    "", icon=":material/delete:", help="הסרת המכשיר", type="tertiary",
                    key=f"remove_{device['id']}"):
                # Opened by the whole page: a refresh of this list would close the window.
                st.session_state.device_to_remove = device
                st.rerun()
        if device["message"]:
            st.caption(("⏳ " if device["status"] == "processing" else "⚠️ ") + device["message"])


def send_device(file, kind, model, nickname, replaces):
    """Return a message to show, or None when the server started to read the manual."""
    data = {"type": kind, "model": model, "nickname": nickname}
    if replaces is not None:
        data["replaces"] = str(replaces)
    return change_devices("POST", "/devices", data=data,
                          files={"file": ("manual.pdf", file.getvalue(), "application/pdf")})


@st.dialog("הסרת מכשיר")
def remove_dialog(device):
    show_name(device)
    if device["status"] == "ready":
        st.markdown("להסיר את המכשיר מהרשימה? התשובות לא יתבססו יותר על החוברת שלו. "
                    "אפשר להחזיר אותו אחר כך דרך \"מכשירים שהוסרו\".")
    else:
        st.markdown("להסיר מהרשימה? החוברת הזו לא נקלטה, ולכן אין מה להחזיר אחר כך.")
    if st.button("הסרה", type="primary", width="stretch"):
        if problem := change_devices("DELETE", f"/devices/{device['id']}"):
            st.warning(problem)
        else:
            st.rerun()                                  # closes the window


def choose_to_delete(device_id):
    """Ask again before deleting this device forever. None: do not delete."""
    st.session_state.device_to_delete = device_id


@st.dialog("מכשירים שהוסרו")
def removed_dialog():
    devices, problem = get_devices(archived=True)
    for device in devices:
        with st.container(key=f"device_removed_{device['id']}", horizontal=True,
                          vertical_alignment="center"):
            show_name(device)
            with st.container(horizontal=True, width="content"):
                restore = st.button("החזרה", key=f"restore_{device['id']}")
                st.button("", icon=":material/delete:", help="מחיקה לתמיד", type="tertiary",
                          key=f"delete_{device['id']}", on_click=choose_to_delete,
                          args=(device["id"],))
        delete = False
        if st.session_state.get("device_to_delete") == device["id"]:
            st.warning("למחוק לתמיד את המכשיר ואת החוברת שלו? אי אפשר לבטל את המחיקה.")
            with st.container(key=f"confirm_{device['id']}", horizontal=True):
                delete = st.button("מחיקה לתמיד", type="primary", key=f"forever_{device['id']}")
                st.button("ביטול", key=f"cancel_{device['id']}", on_click=choose_to_delete,
                          args=(None,))
        if restore or delete:
            path = f"/devices/{device['id']}"
            problem = (change_devices("DELETE", path, params={"forever": True}) if delete
                       else change_devices("POST", f"{path}/restore"))
            if not problem:
                st.rerun()                              # closes the window
    if problem:
        st.warning(problem)


@st.dialog("הוספת מכשיר")
def device_dialog():
    devices, _ = get_devices()
    file = st.file_uploader(f"חוברת ההוראות (PDF, עד {MAX_PDF_MB} מגה)", type="pdf",
                            max_upload_size=MAX_PDF_MB)
    kind = st.selectbox("סוג המכשיר", DEVICE_TYPES, index=None, accept_new_options=True,
                        placeholder="אפשר לבחור או לכתוב")
    model = st.text_input("דגם", max_chars=MAX_FIELD, placeholder="למשל Samsung RT58")
    nickname = st.text_input("שם (לא חובה)", max_chars=MAX_FIELD, placeholder="למשל המקרר במרתף")

    kind, replaces = (kind or "").strip(), None
    same = {d["id"]: d for d in devices if d["type"] == kind and d["status"] == "ready"}
    if same:
        replaces = st.radio(
            f"כבר יש ברשימה {as_plain(kind)}. לבטל את הישן?", [None, *same],
            format_func=lambda i: "לא, להשאיר" if i is None else
            f"כן, לבטל את {as_plain(same[i]['nickname'] or same[i]['model'])}")
        st.caption("המכשיר הישן יוסתר רק אחרי שהחוברת החדשה מוכנה.")

    if st.button("הוספה", type="primary", use_container_width=True):
        if not (file and kind and model.strip()):
            st.warning("כדאי לצרף חוברת ולמלא סוג ודגם.")
        elif problem := send_device(file, kind, model, nickname, replaces):
            st.warning(problem)
        else:
            st.rerun()                                  # closes the window


def show_devices():
    """Show the devices panel. Return False when the devices could not be loaded."""
    with st.container(key="devices_title", horizontal=True, vertical_alignment="center"):
        st.header("המכשירים שלי", width="content")
        if st.button("", icon=":material/add:", help="הוספת מכשיר", key="add_device"):
            device_dialog()
    st.session_state.loaded_devices = devices, problem = get_devices()
    reading = any(d["status"] == "processing" for d in devices)
    st.fragment(show_device_list, run_every=REFRESH_SECONDS if reading else None)()
    if device := st.session_state.pop("device_to_remove", None):
        remove_dialog(device)
    return not problem


st.set_page_config(page_title="היד השלישית שלי", page_icon=logo())
st.html(STYLE)
if "token" not in st.session_state:      # a new tab or a refresh
    st.session_state.token = st.context.cookies.get(COOKIE)
update_cookie()
if not st.session_state.token:
    show_welcome()
    show_login()
    st.stop()
if "user" not in st.session_state and (trouble := load_user()):
    show_welcome()
    st.warning(trouble)
    st.stop()
if "chat" not in st.query_params:        # the address keeps the chat's id
    new_chat()

with st.sidebar:
    loaded = show_devices()
    with st.container(key="panel_bottom"):
        if loaded and get_devices(archived=True)[0] and st.button(
                "מכשירים שהוסרו", width="stretch"):
            choose_to_delete(None)                      # forget a question from last time
            removed_dialog()
        st.button("שיחה חדשה", use_container_width=True, on_click=new_chat)
show_profile_button()
chat = saved_chat(st.session_state.user["id"], st.query_params["chat"])

quoted = st.bottom.empty()               # above the input, which goes to the bottom by itself
# Not inside st.bottom: then the page would not scroll to a new answer.
typed = st.chat_input("מה תרצו לשאול?", max_chars=MAX_QUESTION)
if typed:
    chat["messages"].append(
        {"role": "user", "text": typed, "quote": st.session_state.pop("quote", None)})
elif "quote" in st.session_state:
    with quoted.container(key="quoted", horizontal=True, vertical_alignment="center"):
        show_quote(st.session_state.quote)
        st.button("", icon=":material/close:", help="ביטול הציטוט", type="tertiary",
                  key="drop_quote", on_click=drop_quote)

if not chat["messages"]:
    show_welcome()
for number in range(len(chat["messages"])):
    show(chat, number)

# Also true when a click or a refresh stopped the page before the answer came.
if chat["messages"] and chat["messages"][-1]["role"] == "user":
    asked = chat["messages"][-1]
    waiting = st.empty()
    with waiting.container(), bubble("assistant", "waiting"):
        show_thinking()
    answer = ask(asked["text"], chat["history"], asked.get("quote"))
    waiting.empty()
    if chat["messages"][-1] is asked:    # not answered meanwhile by the same chat elsewhere
        chat["history"] = next_history(chat["history"], asked["text"], answer, asked.get("quote"))
        chat["messages"].append({**answer, "role": "assistant"})
    show(chat, len(chat["messages"]) - 1)
