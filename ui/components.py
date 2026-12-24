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

INK, SOFT, LINE, PANEL = "#f5eaea", "#bfa3a8", "#46343a", "#241a1d"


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


def contact_sheet(person, chosen):
    """Six pictures of one person on a strip of film, with a grease-pencil ring when chosen."""
    frames = {t: m for tr in person.tracks for t, m in tr.frames.items()}
    times = sorted(frames)
    figures = ""
    for t in [times[int(i)] for i in np.linspace(0, len(times) - 1, 6)]:
        src = base64.b64encode(frames[t]["patch"].tobytes()).decode()
        figures += f'<figure><img alt="" src="data:image/jpeg;base64,{src}"><figcaption>{clock(t / config.FPS)}</figcaption></figure>'
    st.html(f'<div class="sheet{"" if chosen else " off"}"><div class="row">{figures}</div>'
            f'{"<div class=ring></div>" if chosen else ""}</div>')


def mouth_film(lips):
    """The mouth pictures as a small moving image."""
    pictures = [Image.fromarray(cv2.resize(f, (210, 210), interpolation=cv2.INTER_CUBIC)) for f in lips[:75]]
    out = io.BytesIO()
    pictures[0].save(out, "GIF", save_all=True, append_images=pictures[1:], duration=40, loop=0)
    return base64.b64encode(out.getvalue()).decode()


def eyepiece(gif, title, text):
    return (f'<div class="eyepiece"><img alt="The mouth, as the models see it" src="data:image/gif;base64,{gif}">'
            f"<p><b>{escape(title)}</b>{escape(text)}</p></div>")


def _style(fig, height):
    fig.update_layout(height=height, margin=dict(l=8, r=16, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Barlow, sans-serif", size=15, color=INK), hoverlabel=dict(bgcolor=PANEL, font_color=INK, bordercolor=LINE),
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
        orientation="h", width=.46, marker=dict(color="#e5495f", cornerradius=4),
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


def condition_chart(rows):
    """The same clips, spoiled in different ways."""
    rows = rows[::-1]
    fig = go.Figure(go.Bar(x=[r["right"] for r in rows], y=[r["title"] for r in rows], orientation="h", width=.56,
                           marker=dict(color=["#e5495f" if r is rows[-1] else "#8f3c4a" for r in rows], cornerradius=4),
                           text=[f"<b>{r['right']}%</b>" for r in rows], textposition="inside", insidetextanchor="start",
                           textfont=dict(color="#fff", size=15), hovertemplate="%{y}: %{x}% of words right<extra></extra>"))
    _style(fig, 42 * len(rows) + 40)
    fig.update_xaxes(range=[0, 101], ticksuffix="%")
    fig.update_yaxes(showgrid=False, tickfont_color=INK)
    return fig


def activity_chart(lines):
    """lines: [(name, color, seconds, value)]. A value above 1 counts as talking."""
    fig = go.Figure()
    for name, color, x, y in lines:
        fig.add_scatter(x=x, y=np.round(y, 2), name=name, mode="lines", line=dict(color=color, width=2),
                        hovertemplate="%{x:.1f} s<br>%{y:.1f} times the talking limit<extra>" + escape(name) + "</extra>")
    fig.add_hline(y=1, line=dict(color=SOFT, dash="dot", width=1.3))
    fig.add_annotation(x=0, xref="paper", y=1, text="Above this line: talking", showarrow=False, xanchor="left", yanchor="bottom",
                       font=dict(color=SOFT, size=13))
    _style(fig, 260)
    fig.update_layout(showlegend=len(lines) > 1, hovermode="x")
    fig.update_xaxes(title="Seconds")
    fig.update_yaxes(title="Lip movement", rangemode="tozero")
    return fig


def label_chart(turns):
    """How many words got each label, per person."""
    names = list(dict.fromkeys(t["name"] for t in turns))
    looks = {"Recognised": ("#f0dcdf", "#170f11"), "Uncertain": ("#b48a92", "#170f11"), "Unintelligible": ("#6b5057", "#ffffff")}
    fig = go.Figure()
    for label, (color, ink) in looks.items():
        n = [sum(w["l"] == label for t in turns if t["name"] == p for w in t["words"]) for p in names]
        fig.add_bar(y=[escape(p) for p in names], x=n, name=label, orientation="h", width=.5, text=[v or "" for v in n], textposition="inside",
                    insidetextanchor="middle", textfont=dict(color=ink, size=15),
                    marker=dict(color=color, line=dict(color="#170f11", width=2)),
                    hovertemplate="%{x} words<extra>" + label + "</extra>")
    _style(fig, 56 * len(names) + 130)
    fig.update_layout(barmode="stack", legend=dict(y=-.32, yanchor="top", traceorder="normal"), margin_t=4)
    fig.update_xaxes(rangemode="tozero")
    fig.update_yaxes(showgrid=False, tickfont_color=INK, autorange="reversed")
    return fig


def transcript_lines(result, clip):
    out = ""
    for t in (t for t in result["turns"] if t["clip"] == clip):
        words = " ".join('<span class="unclear" title="Could not be read">unclear</span>' if w["label"] == "Unintelligible"
                         else f'<span class="uncertain">{escape(w["text"])}</span>' if w["label"] == "Uncertain" else escape(w["text"])
                         for w in t["words"])
        out += (f'<div class="line"><time>{clock(t["start"])} to {clock(t["end"])}</time>'
                f'<b>{escape(result["names"][f"{clip}:{t["person"]}"])}</b>{words or "<i>Lips move, but no words could be read</i>"}</div>')
    st.html(out or "<p>No speech was found for the chosen people.</p>")

