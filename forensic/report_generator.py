"""Exports: TXT for reading, CSV and JSON for other software, PDF for people."""
import csv
import io
import json
from pathlib import Path

import matplotlib
from fpdf import FPDF
from fpdf.enums import XPos, YPos

import config
from forensic.hashing import sha256_of_bytes
from forensic.metadata import LIMITATIONS
from pipeline.transcript_generator import plain
from utils.helpers import clock, size_text

LEGEND = "(?) marks an uncertain word. [unclear] marks a word that could not be read."


def setting_name(key):
    return key.replace("_", " ").capitalize().replace("Ctc", "CTC").replace("Flare", "FLARE")


def name_of(result, person_id, clip):
    return result["names"].get(f"{clip}:{person_id}", person_id)


def as_txt(result):
    out = [f"{config.APP_NAME} transcript", f"Made {result['processing']['finished_utc']}", "", config.DISCLAIMER, "", LEGEND, ""]
    for i, clip in enumerate(result["clips"]):
        out += [f"File: {clip['file']['name']}", f"SHA-256: {clip['file']['sha256']}", ""]
        turns = [t for t in result["turns"] if t["clip"] == i]
        out += [f"[{clock(t['start'])} - {clock(t['end'])}] {name_of(result, t['person'], i)}: {plain(t['words'])}" for t in turns]
        out += ["No speech was found." if not turns else "", ""]
    return "\n".join(out)


def as_json(result):
    """Everything, without the internal numbers used for calibration."""
    clean = json.loads(json.dumps(result))
    for t in clean["turns"]:
        for w in t["words"]:
            w.pop("features", None)
        t["speaker_name"] = name_of(result, t["person"], t["clip"])
        t["text"] = plain(t["words"])
    clean["disclaimer"], clean["limitations"] = config.DISCLAIMER, LIMITATIONS
    clean["reading_the_numbers"] = {
        "chance": "Estimated chance that the word is right, from the test described under processing.certainty.",
        "raw_score": "Log-score of the models. Higher is better, but it is not a probability.",
        "share": "Weight of this word among the candidate sentences. It is not a probability of being right."}
    return json.dumps(clean, indent=2, ensure_ascii=False)


def as_csv(result):
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(["file", "speaker", "start", "end", "word", "label", "chance", "alternatives"])
    for t in result["turns"]:
        for x in t["words"]:
            speaker = name_of(result, t["person"], t["clip"])
            speaker = "'" + speaker if speaker[:1] in "=+-@" else speaker       # keep spreadsheets from running it
            w.writerow([result["clips"][t["clip"]]["file"]["name"], speaker, x["start"], x["end"], x["text"], x["label"],
                        "" if x["chance"] is None else x["chance"], " / ".join(a["text"] for a in x["alternatives"])])
    return f.getvalue()


class _Pdf(FPDF):
    def __init__(self):
        super().__init__(format="A4")
        fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
        for style, file in (("", "DejaVuSans.ttf"), ("B", "DejaVuSans-Bold.ttf"), ("I", "DejaVuSans-Oblique.ttf")):
            self.add_font("dv", style, str(fonts / file))
        self.set_margins(18, 16, 18)
        self.set_auto_page_break(True, 20)
        self.set_title(f"{config.APP_NAME} report")

    def footer(self):
        self.set_y(-14)
        self.set_font("dv", "", 7.5)
        self.set_text_color(110)
        self.cell(0, 5, f"{config.APP_NAME} {config.VERSION}. AI-generated. Not verified evidence.")
        self.cell(0, 5, f"Page {self.page_no()} of {{nb}}", align="R")

    def heading(self, text):
        if self.get_y() > 250:
            self.add_page()
        self.ln(4)
        self.set_font("dv", "B", 12.5)
        self.set_text_color(126, 26, 48)
        self.cell(0, 8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(25)

    def para(self, text, size=9.5, style="", gap=1.5):
        self.set_font("dv", style, size)
        self.multi_cell(0, size * 0.52, text, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(gap)

    def facts(self, rows, widths=(48, 126)):
        self.set_font("dv", "", 8.8)
        self.set_draw_color(205)
        with self.table(col_widths=widths, line_height=5.2, borders_layout="HORIZONTAL_LINES", first_row_as_headings=False,
                        text_align="LEFT", padding=.7) as table:
            for k, v in rows:
                row = table.row()
                self.set_font("dv", "B", 8.8)
                row.cell(str(k))
                self.set_font("dv", "", 8.1 if k == "SHA-256" else 8.8)
                row.cell({"True": "Yes", "False": "No"}.get(str(v), str(v)))


def _safe(text):
    """The report font covers Latin, Greek and Cyrillic. Other letters are replaced so the PDF never breaks."""
    return "".join(c if ord(c) < 0x530 or 0x2000 <= ord(c) < 0x2200 else "?" for c in text)


def as_pdf(result):
    pdf = _Pdf()
    pdf.add_page()
    pdf.set_font("dv", "B", 19)
    pdf.set_text_color(25)
    pdf.cell(0, 11, "Lip reading analysis report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    p = result["processing"]
    pdf.para(f"Made by {p['app']} {p['version']} on {p['finished_utc'].replace('T', ' ').replace('+00:00', ' UTC')}", 9)
    pdf.set_fill_color(253, 236, 239)
    pdf.set_draw_color(178, 58, 81)
    pdf.set_font("dv", "B", 9.2)
    pdf.multi_cell(0, 5.2, config.DISCLAIMER, border=1, fill=True, padding=3, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_fill_color(255)
    pdf.set_draw_color(205)

    pdf.heading("Transcript")
    pdf.para(LEGEND, 8.5, "I")
    for i, clip in enumerate(result["clips"]):
        turns = [t for t in result["turns"] if t["clip"] == i]
        if len(result["clips"]) > 1:
            pdf.para(_safe(f"Clip {i + 1}: {clip['file']['name']}"), 9.5, "B")
        if not turns:
            pdf.para("No speech was found for the chosen people.")
        for t in turns:
            pdf.set_font("dv", "B", 8.8)
            also = "   (someone else moves their lips at the same time)" if t["at_the_same_time"] else ""
            pdf.multi_cell(0, 5, _safe(f"{name_of(result, t['person'], i)}   {clock(t['start'])} to {clock(t['end'])}{also}"),
                           new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.para(plain(t["words"]) or "[unclear]", 10.5, gap=2.5)

    doubtful = [(t, w) for t in result["turns"] for w in t["words"] if w["label"] != "Recognised"]
    pdf.heading("Uncertain and unintelligible words")
    if doubtful:
        pdf.set_font("dv", "", 8.5)
        with pdf.table(col_widths=(30, 40, 30, 34, 40), line_height=5, borders_layout="HORIZONTAL_LINES", text_align="LEFT",
                       padding=0.8) as table:
            table.row(["Time", "Speaker", "Best guess", "Label", "Other candidates"])
            for t, w in doubtful[:120]:
                table.row([clock(w["start"]), _safe(name_of(result, t["person"], t["clip"])), w["text"], w["label"],
                           ", ".join(a["text"] for a in w["alternatives"]) or "none"])
        if len(doubtful) > 120:
            pdf.para(f"{len(doubtful) - 120} more are in the JSON and CSV files.", 8.5)
    else:
        pdf.para("None.")

    for i, clip in enumerate(result["clips"]):
        f = clip["file"]
        pdf.heading("Original file" if len(result["clips"]) == 1 else f"Original file {i + 1}")
        pdf.facts([("File name", _safe(f["name"])), ("SHA-256", f["sha256"]), ("Size", f"{size_text(f['size_bytes'])} ({f['size_bytes']} bytes)"),
                   ("Format", f"{f['container']}, {f['codec']}"), ("Picture", f"{f['width']} x {f['height']} pixels"),
                   ("Frame rate", f"{f['frames_per_second']} per second, {f['frames']} frames"),
                   ("Duration", f"{f['duration_seconds']} seconds"),
                   ("Sound track", "Present, but not used" if f["sound_track_present"] else "None"),
                   ("Camera shots", clip["shots"]), ("Notes", " ".join(f["warnings"]) or "None")])
        for person in clip["people"]:
            q = person["quality"]
            pdf.ln(2)
            if pdf.get_y() > 235:
                pdf.add_page()
            pdf.para(_safe(f"{person['name']} (track {person['id']})"), 9.5, "B", 0.5)
            pdf.facts([("Face quality", f"{q['grade']}. " + " ".join(q["reasons"])),
                       ("On screen", f"{clock(q['first_seen'])} to {clock(q['last_seen'])}, measured in {q['frames_seen']} frames"),
                       ("Mouth", f"{q['mouth_pixels']} pixels wide, head turned about {q['head_turn_degrees']} degrees"),
                       ("Mouth not visible", ", ".join(f"{clock(a)} to {clock(b)}" for a, b in person["hidden"]) or "No long gaps"),
                       ("Read", "Yes" if person["read"] else "No, not chosen")])

    pdf.heading("How it was processed")
    s = p["settings"]
    pdf.facts([("Reading mode", p["reading_mode"]), ("Engine", f"{p['engine']} on {p['device']}")] +
              [(setting_name(k), v) for k, v in s.items()] +
              [(m["name"], f"{m['version']}. {m['licence']}. {m['source']}") for m in p["models"]])
    if c := p["certainty"]:
        pdf.heading("What the labels mean")
        pdf.para(f"The labels were tested on {c['tested_on_words']} words from {c['tested_on_clips']} clips with known sentences. {c['note']}")
        pdf.facts([(k, f"{v['right']:.0%} of these words were right in the test ({v['words']} words)" if v["right"] is not None
                    else "Did not occur in the test") for k, v in c["labels"].items()])
    pdf.heading("Limitations")
    for text in LIMITATIONS:
        pdf.para("•  " + text, 8.6, gap=.6)
    return bytes(pdf.output())


def bundle(result):
    """All exports and their fingerprints."""
    files = {"transcript.txt": as_txt(result).encode(), "results.json": as_json(result).encode(),
             "words.csv": as_csv(result).encode("utf-8-sig"), "report.pdf": as_pdf(result)}
    return files, {n: sha256_of_bytes(b) for n, b in files.items()}
