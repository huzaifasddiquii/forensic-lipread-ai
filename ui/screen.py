"""The one screen of the app: choose a video, press one button, see what was said."""
import json

import streamlit as st

import config
from forensic import metadata, report_generator
from models.mouth_extractor import cut_mouths
from ui import components as ui
from ui import session
from utils.downloads import ModelDownloadError
from utils.helpers import clock
from utils.logging_config import get_logger
from utils.validation import VideoProblem

log = get_logger("lipread.app")
EXAMPLE = config.ASSETS / "example_conversation.mp4"
FACES = 0.4                     # share of the progress bar for finding the faces, the rest is reading


def show():
    s, page = session.state(), st.empty()
    if s.result:
        with page.container():
            again = result()
        if again:
            with page.container():
                work()
            st.rerun()
    else:
        with page.container():
            videos = start()
        if videos:
            with page.container():
                work(videos)
            st.rerun()


# ---- 1. choose a video ---------------------------------------------------------------------------------------
def start():
    """Returns the videos as [(name, bytes)] once the button is pressed."""
    s = session.state()
    left, right = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with right:
        ui.hero()
    with left:
        st.title("Read lips from a silent video")
        ui.lede("Upload a video of people speaking English. The app watches their lips and writes down the words.")
        if s.problem:
            st.error(s.problem)
        with st.container(key="card"):
            files = st.file_uploader("Your video", type=config.VIDEO_TYPES, accept_multiple_files=True,
                                     help=f"MP4, MOV, AVI and others, up to {config.MAX_UPLOAD_MB} MB and {config.MAX_SECONDS} seconds. "
                                          f"If each person was filmed separately, add up to {config.MAX_CLIPS} clips in the order they speak.")
            typed = st.text_input("Names they may say (optional)", s.expected, max_chars=300, placeholder="Huzaifa Siddiqui, Priya",
                                       help="Many names look the same on the lips. If you know which ones may come up, type them here, "
                                            "separated by commas. The report lists what you typed.")
            allowed = st.checkbox("I am allowed to analyse this video", s.allowed)
            pressed = st.button("Read the lips", type="primary", width="stretch", disabled=not files)
            if pressed and not allowed:
                st.warning("Tick the box above first.")
            if len(files or []) > config.MAX_CLIPS:
                st.warning(f"Please use at most {config.MAX_CLIPS} clips at once.")
            with st.expander("More settings"):
                quick = st.toggle("Faster, with a few more mistakes", s.engine == "fast", help="One model reads the lips instead of two.")
                look = st.toggle("Look for names of people", s.find_names, help="Compares the lips with a long list of names.")
                grid = st.toggle("The video is from the GRID corpus", False, help="Only for sentences like “place red at g nine now”.")
        example = st.button("Try it with an example", type="tertiary", icon=":material/play_circle:")
    ui.notice()
    a, b = st.columns(2, gap="large")
    with a.expander("How often is it right?"):
        accuracy()
    with b.expander("Which videos work best?"):
        st.markdown("- The face looks at the camera and is well lit.\n- The mouth is not covered and at least 30 pixels wide. 4K helps when the person stands far away.\n"
                    "- One or two people, speaking English at a normal speed.\n- A video lying on its side is fine. It is turned upright by itself.")
    if entries := session.saved():
        with st.expander("Earlier readings"):
            for e in entries:
                if st.button(f"{e['title']}, {e['saved']}", key=f"open_{e['id']}", type="tertiary"):
                    session.reopen(e)
                    st.rerun()
    if example:
        s.engine, s.mode, s.expected = "best", "commands", ""
        return [(EXAMPLE.name, EXAMPLE.read_bytes())]
    if pressed and allowed and len(files) <= config.MAX_CLIPS:
        s.engine, s.mode, s.allowed = "fast" if quick else "best", "commands" if grid else "open", True
        s.expected, s.find_names = typed, look
        return [(f.name, f.getvalue()) for f in files]
    return None


def accuracy():
    data = json.loads((config.ASSETS / "accuracy.json").read_text())
    st.plotly_chart(ui.accuracy_chart(data["sets"]), width="stretch", config={"displayModeBar": False}, theme=None)
    st.write(data["note"])


# ---- 2. watch it work ----------------------------------------------------------------------------------------
def work(videos=()):
    """Find the faces in new videos and read them, or read the same video again. A problem is kept for the next screen."""
    s = session.state()
    s.problem = None
    begin = FACES if videos else 0.0
    st.html("<style>.st-key-dark { opacity: 0; pointer-events: none; }</style>")               # a click on the switch would stop the reading
    st.title("Reading the lips")
    film, bar = st.empty(), st.progress(0.0, "Opening the video")
    try:
        if videos:
            session.reset()
            for n, (name, data) in enumerate(videos):
                s.clips.append(session.add_clip(name, data, lambda share, text, n=n: bar.progress(min(1.0, (n + share) / len(videos)) * begin, text)))
            session.set_default_names()
        mouths = [(i, c, p) for i, c in enumerate(s.clips) for p in c.scan.people if s.chosen[f"{i}:{p.id}"]]
        if not mouths:
            raise VideoProblem("No face was found. Use a video where at least one face is clearly visible.")
        film.html(ui.films([(_face(p), s.names[f"{i}:{p.id}"]) for i, c, p in mouths[:4]]))
        session.read(lambda share, text: bar.progress(min(1.0, begin + share * (1 - begin)), text))
    except VideoProblem as e:
        s.problem = str(e)
    except ModelDownloadError as e:
        s.problem = f"The models could not be downloaded. {e}. Check the internet connection and try again."
    except MemoryError:
        s.problem = "This video needs more memory than the server has. Cut out a shorter part, or save it in Full HD (1080p), and try again."
    except Exception:
        log.exception("reading failed")
        s.problem = "Something went wrong with this video. Try again. If it happens again, save it as an MP4 in Full HD (1080p) first."
    if s.problem and videos:
        session.reset()


def _face(person):
    frames = max((t.frames for t in person.tracks), key=len)
    first = min(frames)
    return ui.face_film(cut_mouths(frames, range(first, min(max(frames) + 1, first + 75)))[1])


# ---- 3. what was said ----------------------------------------------------------------------------------------
def result():
    """Returns True when the same video should be read again."""
    s = session.state()
    r = s.result
    head, new = st.columns([4, 1], vertical_alignment="center")
    head.title("What the lips say")
    if new.button("New video", icon=":material/add:", width="stretch"):
        session.reset()
        s.expected, s.problem = "", None
        st.rerun()
    if s.problem:
        st.error(s.problem)
    for text in dict.fromkeys(w for c in r["clips"] for w in c["file"]["warnings"]):
        st.caption(text)
    ui.player(s.player)
    again = correct() if s.clips else False
    ui.notice()
    downloads(r)
    with st.expander("All details"):
        details(r)
    return again


def correct():
    """Names: of the people in the picture, and spoken ones. Everything here is optional."""
    s = session.state()
    r, again = s.result, False
    people = [(f"{i}:{p.id}", p) for i, c in enumerate(s.clips) for p in c.scan.people]
    left, right = st.columns(2, gap="large")
    if s.mode == "open":
        with left:
            st.subheader("A spoken name is wrong?")
            found = next((seg["name"] for t in r["turns"] for seg in t["segments"] if seg.get("name")), None)
            if found and found["others"]:
                right_one = st.pills("Tap the right one, and the video is read again with it", found["others"][:6], key=f"right_{found['name']}")
                if right_one and right_one not in s.expected:
                    s.expected, s.find_names, again = ", ".join(dict.fromkeys([right_one, *(x.strip() for x in s.expected.split(",") if x.strip())])), True, True
            with st.form("spoken_names", border=False):
                typed = st.text_input("Names they may say", s.expected, max_chars=300, placeholder="Huzaifa Siddiqui, Priya",
                                      help="The lips still decide. A name that does not fit is not used.")
                if st.form_submit_button("Read again with these names"):
                    s.expected, s.find_names, again = typed, True, True
    else:
        right = left
    with right:
        st.subheader("Who is in the video?")
        for key, p in people:
            face, name, read = st.columns([.6, 2.4, 1], vertical_alignment="center")
            face.image(p.thumb, width=56)
            new = (name.text_input("Name of this person", s.names[key], max_chars=40, key=f"n_{key}", label_visibility="collapsed") or "").strip()
            if new and new != s.names[key]:
                session.rename(key, new)
                st.rerun()
            if len(people) > 1:
                s.chosen[key] = read.checkbox("Read", s.chosen[key], key=f"t_{key}")
        if len(people) > 1 and set(session.chosen_keys()) != set(s.was_read) and session.chosen_keys():
            again = st.button("Read again with these people") or again
    return again


def downloads(r):
    files, prints = report_generator.bundle(r)
    a, b, c, d = st.columns(4)
    a.download_button("Report (PDF)", files["report.pdf"], "report.pdf", "application/pdf", type="primary", width="stretch", on_click="ignore")
    for place, (name, label, kind) in zip((b, c, d), (("transcript.txt", "Text", "text/plain"), ("words.csv", "Excel (CSV)", "text/csv"),
                                                      ("results.json", "Data (JSON)", "application/json"))):
        place.download_button(label, files[name], name, kind, width="stretch", on_click="ignore")
    session.state().prints = prints


def details(r):
    s = session.state()
    check, faces, file, others, method = st.tabs(["Words to check", "Faces", "Original file", "Other guesses", "Method and limits"])
    with check:
        doubtful = [(t, w) for t in r["turns"] for w in t["words"] if w["label"] != "Recognised"]
        if doubtful:
            ui.table([{"Time": clock(w["start"]), "Speaker": report_generator.name_of(r, t["person"], t["clip"]), "Best guess": w["text"],
                           "Label": w["label"], "Could also be": ", ".join(a["text"] for a in w["alternatives"])} for t, w in doubtful])
        else:
            st.write("Every word is marked as recognised. Mistakes are still possible.")
        fit = r["processing"]["certainty"]
        if fit:
            st.write(" ".join(f"In tests, {v['right']:.0%} of {v['words']} words marked {k.lower()} were right." for k, v in fit["labels"].items() if v["words"] >= 10))
    with faces:
        ui.table([{"Name": x["name"], "Read": x["read"], "Quality": x["quality"]["grade"],
                       "On screen": f"{clock(x['quality']['first_seen'])} to {clock(x['quality']['last_seen'])}",
                       "Mouth width (pixels)": x["quality"]["mouth_pixels"], "Head turn (degrees)": x["quality"]["head_turn_degrees"],
                       "Mouth not visible": ", ".join(f"{clock(a)} to {clock(b)}" for a, b in x["hidden"]) or "No long gaps",
                       "Remarks": " ".join(x["quality"]["reasons"]) or "None"} for c in r["clips"] for x in c["people"]])
    with file:
        for c in r["clips"]:
            ui.facts(ui.file_rows(c["file"]) + [("Camera shots", c["shots"])])
        st.write("Fingerprints (SHA-256) of the files you can download above. If a file is changed later, its value no longer matches.")
        ui.facts(list(s.prints.items()))
    with others:
        st.write("The raw score is a log-score. Higher is better, but it is not a probability.")
        for t in r["turns"]:
            for seg in t["segments"]:
                slow = f", read in slow motion ({seg['slow_motion']:g} times slower)" if seg.get("slow_motion", 1) > 1 else ""
                st.markdown(f"**{ui.escape(report_generator.name_of(r, t['person'], t['clip']))}**, {clock(seg['start'])} to {clock(seg['end'])}{slow}")
                ui.table([{"Sentence": x["text"], "Raw score": x["raw_score"]} for x in seg["candidates"]])
    with method:
        p = r["processing"]
        ui.facts([("Finished", p["finished_utc"].replace("T", " ").replace("+00:00", " UTC")), ("App", f"{p['app']} {p['version']}"),
                  ("Reading mode", p["reading_mode"]), ("Engine", f"{p['engine']} on {p['device']}")] +
                 [(report_generator.setting_name(k), ("Yes" if v else "No") if isinstance(v, bool) else v) for k, v in p["settings"].items()] +
                 [(m["name"], f"{m['version']}. {m['licence']}.") for m in p["models"]])
        for text in metadata.LIMITATIONS:
            st.markdown("- " + text)
