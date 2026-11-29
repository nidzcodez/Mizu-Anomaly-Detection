"""Small 'view source' GitHub button shown on every page."""
import base64
import streamlit as st

GITHUB_URL = "https://github.com/nidzcodez/Mizu-Anomaly-Detection"

_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="#17324D"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>'
)

_CSS = (
    ".mizu-gh{position:fixed;right:18px;bottom:18px;z-index:999;width:42px;height:42px;"
    "display:flex;align-items:center;justify-content:center;background:#fff;"
    "border:1px solid #D9E4EA;border-radius:50%;box-shadow:0 2px 8px rgba(23,50,77,.12);"
    "transition:transform .15s ease,box-shadow .15s ease}"
    ".mizu-gh:hover{transform:translateY(-2px);box-shadow:0 6px 16px rgba(53,109,193,.25)}"
    ".mizu-gh img{width:22px;height:22px}"
)


def render():
    b64 = base64.b64encode(_SVG.encode("utf-8")).decode("ascii")
    st.markdown(
        "<style>" + _CSS + "</style>"
        '<a class="mizu-gh" href="' + GITHUB_URL + '" target="_blank" rel="noopener noreferrer" '
        'title="View source on GitHub" aria-label="View source on GitHub">'
        '<img alt="GitHub" src="data:image/svg+xml;base64,' + b64 + '"></a>',
        unsafe_allow_html=True,
    )
