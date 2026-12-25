"""The seven pages. Each one is a function; app.py puts them in the menu."""
import json
import time

import streamlit as st

import config
from forensic import metadata, report_generator
from models.mouth_extractor import cut_mouths
from pipeline.inference import speech_parts
from ui import components as ui
from ui import session
from utils.downloads import ModelDownloadError, missing
from utils.helpers import clock
from utils.logging_config import get_logger
from utils.validation import VideoProblem

log = get_logger("lipread.app")
PAGES = {}                      # filled by app.py: name -> st.Page


def _go(name, label, primary=True):
    if st.button(label, type="primary" if primary else "secondary", key=f"go_{name}_{label}"):
        st.switch_page(PAGES[name])


def _need(ready, text, page, label):
    if not ready:
        st.info(text)
        _go(page, label)
        st.stop()


def dashboard():
    s = session.state()
    ui.hero()
    st.title("Read what was said when there is no sound")
    ui.lede("Give it a silent video of people talking in English. It finds each face, follows the lips and writes the "
            "conversation, with a clear mark on every word it is not sure about.")
    ui.notice()
    _go("upload", "Upload a video")

    st.header("How often is it right?")
    path = config.ASSETS / "accuracy.json"
    if path.exists():
        data = json.loads(path.read_text())
        st.plotly_chart(ui.accuracy_chart(data["sets"]), width="stretch", config={"displayModeBar": False})
        st.write(data["note"])
        worse = config.ASSETS / "conditions.json"
        if worse.exists():
            with st.expander("What makes it worse?"):
                st.write("The same TED clips again, made worse on purpose, read with the faster setting.")
                st.plotly_chart(ui.condition_chart(json.loads(worse.read_text())), width="stretch", config={"displayModeBar": False})
    else:
        st.write("This installation has not been tested yet. Run `python -m evaluation.evaluate` on clips with known sentences.")

    left, right = st.columns(2, gap="large")
    with left:
        st.header("Models")
        for name, card in config.MODEL_CARDS.items():
            keys = {"Auto-AVSR": ["avsr_encoder", "avsr_decoder"], "FLARE Large": ["flare_encoder", "flare_decoder"],
                    "YuNet": ["detector"]}.get(name, ["landmarks"])
            todo = missing(keys)
            size = sum(config.FILES[k].megabytes for k in todo)
            st.markdown(f"**[{name}]({card['source']})**: " + (f"downloads on first use ({size} MB)" if todo else "ready"))
    with right:
        st.header("Videos you can use")
        st.write(f"MP4, AVI and MOV, up to {config.MAX_UPLOAD_MB} MB and {config.MAX_SECONDS} seconds each. MPG, WEBM and MKV work too. "
                 "A clear face, turned to the camera, with a mouth at least 30 pixels wide gives the best result.")

    st.header("Saved analyses")
    entries = session.saved()
    if not entries:
        st.write("Nothing saved yet. You can save an analysis on the Download page." +
                 ("" if config.SAVE_TO_DISK else " Saved analyses stay until you close this browser tab, and only you can see them."))
    for e in entries:
        a, b = st.columns([4, 1], vertical_alignment="center")
        a.markdown(f"**{ui.escape(e['title'])}**, saved {e['saved']}")
        if b.button("Open", key=f"open_{e['id']}", width="stretch"):
            session.reopen(e)
            st.switch_page(PAGES["transcript"])
    if s.result:
        st.header("Current analysis")
        _go("transcript", "Go to the transcript", primary=False)


def _process(items, mode, engine):
    """Check every clip and find the faces. On a problem, explain it and keep nothing."""
    s = session.state()
    session.reset()
    s.mode, s.engine = mode, engine
    try:
        with st.status("Checking the video", expanded=True) as status:
            for name, data in items:
                status.update(label=f"Checking {name}", expanded=True)
                bar = st.progress(0.0, "Starting")
                clip = session.add_clip(name, data, lambda share, text, b=bar, n=name: b.progress(min(1.0, share), f"{n}: {text}"))
                s.clips.append(clip)
                n = len(clip.scan.people)
                bar.progress(1.0, f"{name}: {n} {'person' if n == 1 else 'people'} found")
            status.update(label="Finished", state="complete", expanded=False)
        session.set_default_names()
    except VideoProblem as e:
        session.reset()
        st.error(str(e))
    except ModelDownloadError as e:
        session.reset()
        st.error(f"The face models could not be downloaded. {e}. Check the internet connection and try again.")
    except MemoryError:
        session.reset()
        st.error("This video needs more memory than the server has, so it was stopped. Cut out a shorter part, or save it in Full HD (1080p), and try again.")
    except RuntimeError:
        session.reset()
        st.error("Something went wrong with this video, and nothing was kept. Try again. If it happens again, save the video as an MP4 in Full HD (1080p) first.")


def upload():
    s = session.state()
    st.title("Upload video")
    ui.lede("One video with everyone in it works best. If each person was filmed separately, add the clips in the order they speak.")
    files = st.file_uploader(f"Videos (MP4, AVI or MOV, up to {config.MAX_CLIPS} clips)", type=config.VIDEO_TYPES, accept_multiple_files=True)
    allowed = st.checkbox("I am allowed to analyse this video, and the people in it agreed or the law permits it.")
    left, right = st.columns(2, gap="large")
    mode = left.radio("What is being said?", ["open", "commands"], index=["open", "commands"].index(s.mode),
                      format_func={"open": "Normal English", "commands": "GRID commands"}.get,
                      captions=["Any words. Use this for real videos.",
                                "Only sentences like “place red at g nine now”. Far more accurate, but only for clips of the GRID corpus."])
    engine = right.radio("Reading", ["best", "fast"], index=["best", "fast"].index(s.engine),
                         format_func={"best": "Best accuracy", "fast": "Faster"}.get,
                         captions=["Two models read the lips and check each other.", "One model. About 2.5 times quicker, with a few more mistakes."])
    if len(files or []) > config.MAX_CLIPS:
        st.error(f"Please use at most {config.MAX_CLIPS} clips at once.")
        return
    go, example = st.columns([1, 1], gap="large")
    if go.button("Check the video and find faces", type="primary", disabled=not (files and allowed)):
        _process([(f.name, f.getvalue()) for f in files], mode, engine)
    if example.button("Use the example conversation", help="Nine seconds, two people from the GRID corpus (CC BY 4.0)"):
        sample = config.ASSETS / "example_conversation.mp4"
        _process([(sample.name, sample.read_bytes())], "commands", engine)
    if files and not allowed:
        st.caption("Tick the box above to continue.")

    for i, clip in enumerate(s.clips):
        st.header(clip.file["name"])
        for w in clip.file["warnings"]:
            st.warning(w)
        a, b = st.columns([1.1, 1], gap="large")
        a.video(clip.preview, muted=True)
        with b:
            ui.facts(ui.file_rows(clip.file))
    if s.clips and all(c.scan for c in s.clips):
        if any(c.scan.people for c in s.clips):
            _go("faces", "Choose who to read")
        else:
            st.error("No face was found. Use a clip where at least one face is clearly visible for half a second or more.")


def faces():
    s = session.state()
    st.title("Choose faces")
    _need(s.clips and any(c.scan and c.scan.people for c in s.clips), "Upload a video first.", "upload", "Upload a video")
    ui.lede("Choose the people whose lips should be read and give them names. If one person appears twice, type the same name both times "
            "and their words will be joined.")
    for i, clip in enumerate(s.clips):
        if len(s.clips) > 1:
            st.header(f"Clip {i + 1}: {clip.file['name']}")
        if clip.scan.shots > 1:
            st.caption(f"The camera cuts between {clip.scan.shots} shots. Faces from different shots were grouped by background and clothes, "
                       "so please check the pictures.")
        for p in clip.scan.people:
            key, q = f"{i}:{p.id}", clip.quality[p.id]
            a, b = st.columns([1.9, 1], gap="large", vertical_alignment="center")
            with b:
                s.chosen[key] = st.toggle("Read this person", s.chosen[key], key=f"t_{key}")
                s.names[key] = (st.text_input("Name", s.names[key], max_chars=40, key=f"n_{key}") or "").strip() or f"Person {p.id[1:]}"
                st.markdown(f"**Face quality: {q['grade'].lower()}**. On screen {clock(q['first_seen'])} to {clock(q['last_seen'])}, "
                            f"mouth {q['mouth_pixels']:.0f} pixels wide, head turned about {q['head_turn_degrees']:.0f}°.")
                for r in q["reasons"]:
                    st.caption(r)
            with a:
                ui.contact_sheet(p, s.chosen[key])
        if clip.scan.people:
            st.subheader("Who is moving their lips, and when")
            act = session.activity(clip)
            st.plotly_chart(ui.activity_chart([(s.names[f"{i}:{p}"], session.color_of(s.names[f"{i}:{p}"]), x, y) for p, (x, y) in act.items()]),
                            width="stretch", config={"displayModeBar": False}, key=f"act_{i}")
    if any(s.chosen.values()):
        _go("read", "Continue to lip reading")
    else:
        st.warning("Choose at least one person.")


def read():
    s = session.state()
    st.title("Lip reading analysis")
    _need(s.clips and any(c.scan and c.scan.people for c in s.clips), "Upload a video first.", "upload", "Upload a video")
    _need(any(s.chosen.values()), "Choose at least one person first.", "faces", "Choose faces")
    ui.lede("The models see only small gray pictures of the mouth and face. They never receive sound.")
    who = [(i, c, p) for i, c in enumerate(s.clips) for p in c.scan.people if s.chosen[f"{i}:{p.id}"]]
    for i, clip, p in who:
        frames = max((t.frames for t in p.tracks), key=len)
        lips, _ = cut_mouths(frames, range(min(frames), min(max(frames) + 1, min(frames) + 75)))
        name = s.names[f"{i}:{p.id}"]
        where = f" in clip {i + 1}" if len(s.clips) > 1 else ""
        st.html(ui.eyepiece(ui.mouth_film(lips), name + where, "This is all the models get to see."))
    st.markdown(f"**Mode:** {'GRID commands' if s.mode == 'commands' else 'normal English'}. **Reading:** "
                f"{config.ENGINES[s.engine]['label'].lower()}. You can change both on the Upload page.")
    talk = sum(b - a for i, c, p in who for t in p.tracks for a, b in speech_parts(t.frames, c.scan.frames)) / config.FPS
    if talk:
        st.caption(f"There are about {talk:.0f} seconds of speech to read. A small server without a graphics card needs roughly "
                   f"{'4 to 5' if s.engine == 'best' else '2'} seconds for each second of speech.")
    if s.mode != "commands":
        s.find_names = st.toggle("Look for names of people", s.find_names, help="About 4,200 first names and surnames from all communities of India "
                                 "and many other countries. The lips decide which one fits best.")
        if s.find_names:
            s.expected = st.text_input("Names that may be spoken (optional)", s.expected, max_chars=300, placeholder="Huzaifa Siddiqui, Priya, Rahul",
                                       help="Separate them with commas. The names you gave the people in the video are used too.")
            st.caption("If you know which names may come up, type them here. It helps a lot, because many names look the same on the lips. "
                       "The report lists what you typed.")
    if st.button("Start reading", type="primary"):
        started, bar = time.time(), st.progress(0.0, "Getting the models ready")
        try:
            session.read(lambda share, text: bar.progress(min(1.0, share), text))
            bar.progress(1.0, f"Finished in {time.time() - started:.0f} seconds")
        except ModelDownloadError as e:
            bar.empty()
            st.error(f"The lip-reading models could not be downloaded. {e}. Check the internet connection and try again.")
            return
        except MemoryError:
            bar.empty()
            st.error("The server ran out of memory. Choose “Faster” on the Upload page or use a shorter clip.")
            return
        except Exception:
            log.exception("reading failed")
            bar.empty()
            st.error("Something went wrong while reading, and nothing was saved. Try again, or try a shorter clip.")
            return
    if s.result:
        words = [w for t in s.result["turns"] for w in t["words"]]
        if words:
            sure = sum(w["label"] == "Recognised" for w in words)
            st.success(f"{len(words)} words found. {sure} are marked as recognised, {len(words) - sure} as uncertain or unintelligible.")
        else:
            st.warning("No speech was found. The lips of the chosen people hardly move, or their mouths can't be seen well enough.")
        _go("transcript", "Open the transcript")


def _result():
    s = session.state()
    _need(s.result, "There is no transcript yet.", "read" if s.clips else "upload", "Start reading" if s.clips else "Upload a video")
    return s.result


def transcript():
    st.title("Transcript")
    result, s = _result(), session.state()
    ui.notice()
    ui.player(s.player)
    doubtful = [(t, w) for t in result["turns"] for w in t["words"] if w["label"] != "Recognised"]
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.header("Words to check")
        if doubtful:
            many = len(result["clips"]) > 1
            st.dataframe([({"Clip": t["clip"] + 1} if many else {}) | {"Time": clock(w["start"]), "Speaker": report_generator.name_of(result, t["person"], t["clip"]), "Best guess": w["text"],
                           "Label": w["label"], "Other candidates": ", ".join(a["text"] for a in w["alternatives"])} for t, w in doubtful],
                         width="stretch", hide_index=True)
        else:
            st.write("Every word is marked as recognised. Mistakes are still possible.")
    with right:
        st.header("How sure is it?")
        if any(t["words"] for t in result["turns"]):
            st.plotly_chart(ui.label_chart(s.player["turns"]), width="stretch", config={"displayModeBar": False})
        fit = result["processing"]["certainty"]
        if fit:
            st.write(" ".join(f"In tests, {v['right']:.0%} of {v['words']} words marked {k.lower()} were right." for k, v in fit["labels"].items() if v["words"] >= 10))
            st.caption(f"Tested on {fit['tested_on_words']} words from {fit['tested_on_clips']} clips. {fit['note']}")
    with st.expander("Other sentences the models considered"):
        st.write("The raw score is a log-score. Higher is better, but it is not a probability.")
        for t in result["turns"]:
            for seg in t["segments"]:
                st.markdown(f"**{ui.escape(report_generator.name_of(result, t['person'], t['clip']))}**, {clock(seg['start'])} to {clock(seg['end'])}")
                st.dataframe([{"Sentence": c["text"], "Raw score": c["raw_score"]} for c in seg["candidates"]], width="stretch", hide_index=True)
                st.caption("On its own, " + "; ".join(f"{m} read “{x}”" for m, x in seg["each_model"].items()) + ".")
    _go("report", "Open the report")


def report():
    st.title("Forensic report")
    result = _result()
    ui.notice()
    p = result["processing"]
    for i, clip in enumerate(result["clips"]):
        st.header("Transcript" if len(result["clips"]) == 1 else f"Transcript of clip {i + 1}: {clip['file']['name']}")
        ui.transcript_lines(result, i)
        st.header("Original file")
        ui.facts(ui.file_rows(clip["file"]) + [("Camera shots", clip["shots"]), ("Notes", " ".join(clip["file"]["warnings"]) or "None")])
        st.header("Faces and mouths")
        st.dataframe([{"Name": x["name"], "Read": x["read"], "Quality": x["quality"]["grade"],
                       "On screen": f"{clock(x['quality']['first_seen'])} to {clock(x['quality']['last_seen'])}",
                       "Mouth width (pixels)": x["quality"]["mouth_pixels"], "Head turn (degrees)": x["quality"]["head_turn_degrees"],
                       "Mouth not visible": ", ".join(f"{clock(a)} to {clock(b)}" for a, b in x["hidden"]) or "No long gaps",
                       "Remarks": " ".join(x["quality"]["reasons"]) or "None"} for x in clip["people"]], width="stretch", hide_index=True)
    st.header("Models and settings")
    ui.facts([("Finished", p["finished_utc"].replace("T", " ").replace("+00:00", " UTC")), ("App", f"{p['app']} {p['version']}"),
              ("Reading mode", p["reading_mode"]), ("Engine", f"{p['engine']} on {p['device']}")] +
             [(report_generator.setting_name(k), ("Yes" if v else "No") if isinstance(v, bool) else v) for k, v in p["settings"].items()] +
             [(m["name"], f"{m['version']}. {m['licence']}.") for m in p["models"]])
    st.header("Limitations")
    for text in metadata.LIMITATIONS:
        st.markdown("- " + text)
    _go("download", "Download the results")


def download():
    session.state()
    st.title("Download")
    result = _result()
    files, prints = report_generator.bundle(result)
    rows = [("report.pdf", "Report as PDF", "The full analysis for people to read.", "application/pdf"),
            ("transcript.txt", "Transcript as TXT", "The conversation with times and names.", "text/plain"),
            ("results.json", "Results as JSON", "Every word, time, label and score for other software.", "application/json"),
            ("words.csv", "Words as CSV", "One word per row, for Excel or Google Sheets.", "text/csv")]
    for name, label, text, kind in rows:
        a, b = st.columns([1, 2.4], vertical_alignment="center", gap="medium")
        a.download_button(label, files[name], name, kind, type="primary" if name == "report.pdf" else "secondary", width="stretch", on_click="ignore")
        b.write(text)
    st.subheader("Fingerprints of these files")
    st.write("Keep these SHA-256 values. If a downloaded file is changed later, its value will no longer match.")
    ui.facts([(k, v) for k, v in prints.items()])
    st.subheader("Save this analysis")
    st.write("Saved on this computer in the outputs folder." if config.SAVE_TO_DISK else
             "It stays in this browser tab only and is gone when you close it. Nothing is stored on the server.")
    if st.button("Save"):
        session.save()
        st.success("Saved. You can open it from the dashboard.")

