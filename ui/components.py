"""Pieces of the pages: HTML parts and charts."""
import base64
import io
import json
from html import escape

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import config
from utils.helpers import clock, size_text

INK, SOFT, LINE, PANEL, LIP = "#2b1218", "#6f4c55", "#ecd6da", "#ffffff", "#c8213f"


def notice():
    st.html(f'<div class="notice" role="note">{escape(config.DISCLAIMER)}</div>')


def lede(text):
    st.html(f'<p class="lede">{escape(text)}</p>')


def facts(rows):
    cells = "".join(f"<tr><td>{escape(str(k))}</td><td>{'<code>' + escape(str(v)) + '</code>' if k == 'SHA-256' else escape(str(v))}</td></tr>"
                    for k, v in rows)
    st.html(f'<table class="facts">{cells}</table>')


def file_rows(f):
    return [("File name", f["name"]), ("Size", size_text(f["size_bytes"])), ("Length", f"{f['duration_seconds']:.1f} seconds"),
            ("Picture", f"{f['width']} x {f['height']} pixels"), ("Frame rate", f"{f['frames_per_second']:g} per second, {f['frames']} frames"),
            ("Format", f"{f['container']}, {f['codec']}"), ("Sound track", "Present, but it is never used" if f["sound_track_present"] else "None"),
            ("SHA-256", f["sha256"])]


def _embed(template, data):
    """Put data into one of our own HTML files. '<' is escaped, so no text from outside can become a tag."""
    page = (config.ROOT / "ui" / template).read_text(encoding="utf-8")
    st.iframe(page.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")))


def hero():
    _embed("hero.html", json.loads((config.ASSETS / "hero_lips.json").read_text()))


def player(data):
    _embed("player.html", data)


def mouth_film(lips):
    """The mouth pictures as a small moving image."""
    pictures = [Image.fromarray(cv2.resize(f, (210, 210), interpolation=cv2.INTER_CUBIC)) for f in lips[:75]]
    out = io.BytesIO()
    pictures[0].save(out, "GIF", save_all=True, append_images=pictures[1:], duration=40, loop=0)
    return base64.b64encode(out.getvalue()).decode()


def films(people):
    """The moving mouths of everyone who is read. people: [(picture, name)]"""
    figures = "".join(f'<figure><img alt="The mouth of {escape(name)}" src="data:image/gif;base64,{gif}"><figcaption>{escape(name)}</figcaption></figure>'
                      for gif, name in people)
    return f'<div class="films">{figures}</div><p class="lede">This is all the models get to see. They never receive sound.</p>'


def _style(fig, height):
    fig.update_layout(height=height, margin=dict(l=8, r=16, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Figtree, sans-serif", size=15, color=INK), hoverlabel=dict(bgcolor=PANEL, font_color=INK, bordercolor=LINE),
                      legend=dict(orientation="h", y=1.12, x=0, font_color=INK))
    fig.update_xaxes(gridcolor=LINE, zeroline=False, tickfont_color=SOFT, title_font_color=SOFT)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, tickfont_color=SOFT, title_font_color=SOFT)
    return fig


def accuracy_chart(sets):
    """Share of words read correctly in each test, with the range that the small test size leaves open."""
    sets = list(sets)[::-1]
    right = [100 * (1 - s["wer"]) for s in sets]
    fig = go.Figure(go.Bar(
        x=right, y=[f"{s['title']}<br><span style='color:{SOFT};font-size:13px'>{s['clips']} clips, {s['words']} words</span>" for s in sets],
        orientation="h", width=.46, marker=dict(color=LIP, cornerradius=4),
        error_x=dict(type="data", symmetric=False, color=INK, thickness=1.4, width=5,
                     array=[100 * (1 - s["wer_95_percent_range"][0]) - r for s, r in zip(sets, right)],
                     arrayminus=[r - 100 * (1 - s["wer_95_percent_range"][1]) for s, r in zip(sets, right)]),
        customdata=[[100 * (1 - s["wer_95_percent_range"][1]), 100 * (1 - s["wer_95_percent_range"][0]), 100 * s["cer"]] for s in sets],
        hovertemplate="%{x:.0f}% of words right<br>Likely range %{customdata[0]:.0f}% to %{customdata[1]:.0f}%<br>"
                      "Wrong letters: %{customdata[2]:.0f}%<extra></extra>"))
    for i, r in enumerate(right):
        fig.add_annotation(x=2, y=i, text=f"<b>{r:.0f}%</b>", showarrow=False, xanchor="left", font=dict(color="#fff", size=17))
    _style(fig, 74 * len(sets) + 60)
    fig.update_xaxes(range=[0, 101], ticksuffix="%", title="Words read correctly")
    fig.update_yaxes(showgrid=False, tickfont_color=INK)
    return fig
