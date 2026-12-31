"""Forensic LipRead AI: visual-only English lip reading.

    streamlit run app.py
"""
import streamlit as st

import config
from ui import screen

st.set_page_config(page_title=config.APP_NAME, page_icon="👄", layout="wide")
st.html(f"<style>{(config.ROOT / 'ui' / 'theme.css').read_text(encoding='utf-8')}</style>")
screen.show()
