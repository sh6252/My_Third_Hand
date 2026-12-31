"""Start the site (navigation.py), with an address that keeps the login in the browser.

Usage: python -m streamlit run frontend/page.py

The page itself cannot save a cookie. This address saves one that scripts cannot read, so a
refresh does not log out.
"""
import re

import streamlit as st
from starlette.responses import Response
from starlette.routing import Route

from backend.auth import SESSION_DAYS

COOKIE = "third_hand_session"


async def save_login(request):
    # Another site cannot send this header, so it cannot replace the login.
    if "x-third-hand" not in request.headers:
        return Response(status_code=403)
    response = Response(status_code=204)
    if request.method == "DELETE":
        response.delete_cookie(COOKIE, httponly=True, samesite="lax")
        return response
    token = (await request.body())[:200].decode("ascii", "replace")
    if not re.fullmatch(r"[\w-]{43}", token, re.ASCII):
        return Response(status_code=422)
    response.set_cookie(COOKIE, token, max_age=SESSION_DAYS * 24 * 60 * 60, httponly=True,
                        samesite="lax", secure=request.url.scheme == "https")
    return response


app = st.App("navigation.py", routes=[Route("/session", save_login, methods=["POST", "DELETE"])])
