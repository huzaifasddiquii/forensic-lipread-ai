"""Forensic LipRead AI: visual-only English lip reading.

    streamlit run app.py
"""
import streamlit as st

import config
from ui import pages, session

st.set_page_config(page_title=config.APP_NAME, page_icon="👄", layout="wide")
st.html(f"<style>{(config.ROOT / 'ui' / 'theme.css').read_text(encoding='utf-8')}</style>")
session.state()

menu = [("dashboard", "Dashboard", ":material/home:"), ("upload", "Upload video", ":material/upload:"),
        ("faces", "Choose faces", ":material/face:"), ("read", "Lip reading", ":material/visibility:"),
        ("transcript", "Transcript", ":material/forum:"), ("report", "Forensic report", ":material/description:"),
        ("download", "Download", ":material/download:")]
pages.PAGES.update({key: st.Page(getattr(pages, key), title=title, icon=icon, url_path=key, default=key == "dashboard")
                    for key, title, icon in menu})
current = st.navigation(list(pages.PAGES.values()))
with st.sidebar:
    st.caption(f"{config.APP_NAME} {config.VERSION}. For research and education, non-commercial use only. Reads English only.")
current.run()
