"""The pages of the site. page.py starts this file.

The legal pages open without a login.
"""
import streamlit as st

from frontend.legal import accessibility, privacy
from frontend.look import STYLE, logo

st.set_page_config(page_icon=logo())
st.html(STYLE)
# Streamlit marks every page as English, and then a screen reader reads Hebrew incorrectly.
st.html("<script>document.documentElement.lang = 'he'</script>", unsafe_allow_javascript=True)
st.navigation([
    st.Page("ui.py", title="היד השלישית שלי", default=True),
    st.Page(privacy, title="מדיניות פרטיות", url_path="privacy"),
    st.Page(accessibility, title="הצהרת נגישות", url_path="accessibility"),
], position="hidden").run()
