"""The look that all the pages share: colors, style and logo."""
from pathlib import Path

import streamlit as st
from PIL import Image

LOGO_FILE = Path(__file__).with_name("Logo.png")
# Darker than in the logo, so that text stands out enough from white (WCAG AA). The same
# turquoise is primaryColor in .streamlit/config.toml.
TURQUOISE = "#1c7f79"
ORANGE = "#d96c06"                       # only for large text and icons
THINKING_SECONDS = 2.5

# Only the texts are right to left: turning the whole page breaks Streamlit's side panel.
STYLE = """
<style>
[data-testid="stMarkdownContainer"], [data-testid="stHeading"],
[data-testid="stCaptionContainer"], [data-testid="stChatInput"] textarea {
    direction: rtl;
    text-align: right;
}
[data-testid="stCaptionContainer"] { color: #595959; opacity: 1; }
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
    border-left: none !important; border-right: 3px solid TURQUOISE; color: #666666;
    opacity: 1 !important;               /* pale by default */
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
[data-testid="stChatMessageAvatarCustom"] { background: ORANGE; color: #ffffff; }

/* The profile picture: a round button at the top right. */
.st-key-profile { position: fixed; top: 0.75rem; right: 1rem; z-index: 999991; width: auto; }
.st-key-profile button {
    width: 3rem; height: 3rem; min-height: 0; padding: 0; overflow: hidden;
    border: 2px solid TURQUOISE; border-radius: 50%; background: ORANGE center / cover;
    color: #ffffff;
}
.st-key-profile button:is(:hover, :focus-visible, [aria-expanded="true"]) {
    border-color: ORANGE; background-color: ORANGE; color: #ffffff;
}
.st-key-profile button div[aria-hidden="true"] { display: none; }     /* the arrow */
/* The window that opens under the picture. */
[data-testid="stPopoverBody"] { direction: rtl; border-radius: 20px; width: 19rem; min-width: 0; }
[data-testid="stPopoverBody"] [data-testid="stText"] {
    direction: ltr; text-align: right; overflow-wrap: anywhere;
}
/* Buttons that show only an icon or a picture. The name is for screen readers. */
:is(.st-key-profile, .st-key-add_device, .st-key-drop_quote, [class*="st-key-remove_"],
    [class*="st-key-delete_"]) button [data-testid="stMarkdownContainer"] {
    position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%);
}
[data-testid="stToolbar"] { margin-right: 4rem; }   /* room for the picture */
[data-testid="stChatMessageAvatarCustom"] { border-radius: 50%; }
.st-key-links [data-testid="stMarkdownContainer"] p { text-align: center; }

.welcome { direction: rtl; text-align: center; padding-top: 6vh; }
/* Miriam comes with Windows. Other computers use the next font in the list. */
.welcome :is(h1, h2, p) { font-family: Miriam, "Miriam Libre", "Varela Round", sans-serif; }
.welcome img { height: 150px; }
.welcome :is(h1, h2, p) { margin: 0; line-height: 1.4; }
.welcome h1 { font-size: 2.4rem; color: TURQUOISE; padding: 0.5rem 0 0; }
.welcome h1 span { color: ORANGE; }
.welcome h2 { font-size: 1.5rem; font-weight: 600; color: TURQUOISE; padding: 0; }
.welcome p { font-size: 1.1rem; font-weight: 600; color: #555555; }
</style>
""".replace("THINKING_SECONDS", str(THINKING_SECONDS)).replace(
    "TURQUOISE", TURQUOISE).replace("ORANGE", ORANGE)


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
