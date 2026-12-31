"""Forensic LipRead AI: visual-only English lip reading.

    streamlit run app.py
"""
import streamlit as st

import config
from ui import components, screen

st.set_page_config(page_title=config.APP_NAME, page_icon=":material/subtitles:", layout="wide")
components.look()
screen.show()
