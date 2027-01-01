# Forensic LipRead AI

Reads the lips of people in silent English video and writes the conversation: who spoke, when, and what they said. Every word is
marked as recognised, uncertain or unintelligible.

**Try it live: [forensic-lipread-ai.streamlit.app](https://forensic-lipread-ai.streamlit.app)**. Press *Try it with an example*.

It uses only the picture. Sound is removed before any analysis, and no text generator corrects or completes the words.

> AI-generated visual speech predictions are probabilistic and may be inaccurate. They are investigative leads, not verified statements
> or standalone forensic evidence. Independent expert review and corroboration are required.

**For research, education and other non-commercial use only.** The pretrained weights do not allow commercial use, see [NOTICE.md](NOTICE.md).

## How accurate is it?

Measured with the finished app on clips with known sentences ([full numbers](evaluation/results)):

| Test | Clips | Words right | Likely range | Words marked "recognised" that were right |
|---|---|---|---|---|
| TED talks (LRS3 test clips) | 26 | **89%** | 83 to 94% | 96% |
| BBC television (LRS2 clips) | 11 | **77%** | 65 to 87% | 92% |
| Harder clips, heads often turned (never used for tuning) | 36 | **70%** | 60 to 79% | 92% |
| GRID commands, command mode | 10 | **92%** | 83 to 98% | 98% (46 words) |
| GRID commands, normal mode | 10 | 50% | 27 to 72% | 72% |

"Words right" is 100% minus the word error rate, so extra words count as mistakes too.

**No lip reader can honestly promise 90 to 95% on every video.** Many sounds look identical on the lips: "pat", "bat" and "mat" cannot be
told apart by sight. The best published result on TED talks is about 87% of words
([FLARE, 2026](https://arxiv.org/abs/2610.19559)), and the same system gets about 66% on harder internet video. What this app does instead
is show which words can be trusted.

What to keep in mind about these numbers:

- The tests are small. The clips come from the public [LipVoicer](https://github.com/lipvoicer/lipvoicer.github.io) demo page, whose authors
  picked some of them as good or bad examples.
- The mix of the two models was tuned on the TED and BBC clips. Checked leave-one-clip-out, the two sets together give 84%.
- The BBC sentences were written down by a speech recognizer from the original sound, so a few may contain small errors.
- The harder clips come from the examples of [souvikg544/lip2speech](https://github.com/souvikg544/lip2speech), also with sentences from a
  speech recognizer. Nothing in this app was tuned on them.
- The last line shows what happens when the model meets sentences unlike normal speech.

### Faces seen from the side

The 73 normal-English clips, sorted by how far the head is turned:

| Head turned | Clips | Words right |
|---|---|---|
| Less than 20 degrees | 43 | 83% |
| 20 to 30 degrees | 22 | 75% |
| 30 to 46 degrees | 8 | 63% |

A full profile was not tested. Expect little there, because half of the mouth is hidden. A video that lies on its side or stands on its head is a
different matter: the app notices it (right in 55 of 55 clips) and turns it upright by itself.

### How much does bad video hurt?

The TED clips again, spoiled on purpose, with the faster single-model setting:

| Video | Words right |
|---|---|
| Original (224 x 224 face clips) | 86% |
| Half the size | 77% |
| A third of the size | 72% |
| Blurry | 78% |
| Dark, low contrast | 72% |
| 12 pictures per second instead of 25 | 64% |
| Strong compression | 21% |

### How fast may people speak?

The networks learned from talks with about 4.6 syllables per second. When speech is fast, or a sentence is hard to read, the app stretches the
video, calculates the pictures in between from the movement of the mouth, and reads again. It keeps the reading of which the networks are surer.
The TED and BBC clips, sped up on purpose:

| Speed | Words right without slow motion | With slow motion |
|---|---|---|
| Normal | 85% | 85% |
| 1.5 times | 64% | 70% |
| 2 times | 37% | 59% |

Slow motion cannot bring back movements that the camera missed. Film fast speakers in good light, so that the pictures are sharp.

### How far away can people stand?

What counts is how many pixels the mouth has. 30 are fine, below 20 it gets hard. With a small face the app takes the pixels straight from the
original 4K picture instead of a smaller working copy, and it searches for faces at higher resolution. In one test a 4K phone video was
shrunk step by step: the sentence was still read when the face was 12 times smaller than in a selfie, and one word was lost at 16 times.
A real room adds noise and blur, so film in 4K, with good light, and use the phone's optical zoom.

## Names of people

The networks learned from English talks. They can only write 5,049 English word pieces, so "Huzaifa Siddiqui" used to come out as "Joseph". Yet
his lips were read well. Beat by beat, the last layer of the network saw:

| Moment | Best English pieces | What was said |
|---|---|---|
| 2.1 s | used, those | **Huz** |
| 2.5 s | save, safe | **zaif** |
| 2.9 s | vers, us | **fa** + S |
| 3.6 s | thing, like | **Siddiqui** |

So this version gives the network new pieces to write with:

1. Two small networks were trained on the 5,049 pieces: each gets the *sounds* of a piece and has to produce the weights of that piece in the last layer.
   Then it does the same for sounds that are no English word, such as "zaif". The two answers are averaged (`training/sound_units.py`).
2. Every name is turned into sounds by rules for Indian, Arabic and Persian spellings, or by an English pronouncing dictionary.
3. The app looks for the places where names are said: after words like "my name is", and at openings such as "my name is", "I am", "I'm" or "myself".
   Openings are searched for in the lips themselves, so they are found even when the sentence was misread.
4. There, all names are laid over the lips beat by beat: about 8,300 first names and 8,300 surnames. Very common names count a bit more, rare ones less.
   A surname is never guessed from the first name.
5. Both lip readers judge the best ones as whole sentences. A name is only used if it fits clearly better than the words read before.

Names that look the same on the lips, such as Huzaifa, Huzefa and Hozefa, count as one. The usual spelling is shown, the others are listed.
If the wrong one is shown, tap the right one below the result and the video is read again with it. Names can also be typed in before reading. Those are
preferred, and the report lists them.

The lists (`assets/first_names.txt`, `assets/surnames.txt`; add your own, one word each) hold names from all regions and communities of India, from
Maharashtra to Mizoram, and from many other countries. Which surnames are common was counted in the electoral rolls of India, 737 million people.

What was measured:

- **A real name:** "my name is Huzaifa Siddiqui" from a phone video, in 18 versions: smaller, compressed like WhatsApp does, darker, blurry, noisy, tilted,
  faster, slower. With nothing typed in, the first name is right in 17 of them and the whole name in 13. In version 1.5 it was 16, with a quarter of the
  names in the list: more names also means more that look alike. This is one video of one person, and the settings were chosen with it.
- **Hidden words:** 78 times, a long English word was hidden among 8,300 first names, and the app was told where to look. By the sounds alone, the right one
  came first for 40% and was among the best five for 58%. The networks in this test were trained without these words.
- **No invented names:** none in 84 passages of normal English. Two came up while the clips above were sped up, both after a misread "I'm". Since then, a name
  after "I am" or "I'm" must fit as clearly as anywhere else, which would have stopped both.
- **Names typed in but never said:** three were typed for the same 84 passages, and none was put in. The closest one reached 10.4 points, the limit is 12.
- **A name with nothing around it** ("Huzaifa Siddiqui." and no "my name is") is not found. The lips alone say too little. Type it in then.

That is why a name is never marked as recognised. The two big networks themselves were not retrained: that would take thousands of videos of people
saying names, and a strong GPU.

## What it can do

- **Conversations.** Follows up to four people, gives each one their own transcript line, and shows the talk in order. Works with people side
  by side, with camera cuts between them, and with a separate clip for each person.
- **One screen, one button.** Upload, press *Read the lips*, see the words. Everything else is optional or folded away.
- **Dark mode.** One switch at the top right. The colours are graded like a film, with teal shadows and warm highlights. Folds of light move behind the page, and a face made of light says a sentence without a sound.
- **Names over heads.** You type the names. The app never tries to recognise who somebody is.
- **A player that shows its work.** Lips are outlined on the video, words light up in time, and any word can be clicked, slowed down and checked.
- **Honest labels.** Uncertain words come with other candidates. Unintelligible words are blocked out instead of guessed.
- **Reports.** PDF, TXT, JSON and CSV with the file's SHA-256, metadata, settings, model versions and limitations.
- **Command mode.** For the GRID corpus only: allows just its 51 words in their fixed order, which cuts mistakes sharply.

## Run it on your computer

On a Mac, double-click `start_mac.command`. It installs everything the first time and opens the app. It needs Python 3.12 or 3.13.

Or do it by hand:

```bash
git clone https://github.com/huzaifasddiquii/forensic-lipread-ai.git
cd forensic-lipread-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first analysis downloads the models (about 810 MB) into `weights/`. To get them in advance:

```bash
python -c "from utils.downloads import path_of; import config; [path_of(k) for k in config.FILES]"
```

Press **Try it with an example** for a first look.

## Put it on Streamlit Community Cloud

1. Push this folder to a GitHub repository. `weights/` stays out, the app downloads it.
2. On [share.streamlit.io](https://share.streamlit.io) choose **Create app**, pick the repository and set the main file to `app.py`.
3. In **Advanced settings** choose Python 3.12. No secrets are needed.
4. Open the app and run the example once, so the models are downloaded before you show it to anyone.

**Will it fit?** Yes. Reading takes at most 1.4 GB of memory and the web pages about 0.3 GB. Community Cloud allows
[about 2.7 GB and 2 CPU cores](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app). Finding faces and reading lips run in a
separate helper process that gives its memory back when it is done, and other visitors wait their turn. If the helper ever fails, the visitor sees
a message and the app keeps running. It has no graphics card: plan 4 to 7 seconds of waiting for each second of speech, and more
when the server is busy. Slow motion takes the longer time, and the very first name takes about 20 seconds extra. "Faster" needs about 2 seconds.

**For many users or long videos**, use a server with more CPU cores or an NVIDIA GPU. The `Dockerfile` works on any container host. With a GPU, replace
`onnxruntime` by `onnxruntime-gpu` in `requirements.txt`; the app then uses it by itself.

### Settings (environment variables)

| Name | Default | Meaning |
|---|---|---|
| `LIPREAD_MAX_SECONDS` | 180 | Longest clip |
| `LIPREAD_MAX_UPLOAD_MB` | 200 | Biggest file. Change `maxUploadSize` in `.streamlit/config.toml` too |
| `LIPREAD_THREADS` | up to 4 | CPU threads for the models |
| `LIPREAD_WEIGHTS` | `weights/` | Where the models are stored |
| `LIPREAD_MODEL_MIRROR` | none | Your own web folder with the model files, in case the public links disappear |
| `LIPREAD_SAVE_TO_DISK` | 0 | 1 keeps saved analyses in `outputs/`. Only for private installations: every visitor could open them |

## How it works

| Step | What happens | Where |
|---|---|---|
| 1. Check | Format, damage, length, frame rate, SHA-256. The original is only read, never changed | `utils/validation.py`, `forensic/` |
| 2. Find and follow faces | YuNet finds faces, a tracker follows each one, camera cuts start new tracks | `models/face_detector.py`, `face_tracker.py` |
| 3. Cut out the mouth | 478 face points, face turned upright and scaled to a standard face, 88 x 88 gray pictures at 25 per second | `models/mouth_extractor.py` |
| 4. Who speaks when | Lip movement above a measured limit counts as talking | `forensic/quality_analysis.py`, `pipeline/inference.py` |
| 5. Read | Two networks look at the clip and at its mirror image, and each judges the other's sentences | `models/visual_speech_model.py`, `pipeline/decoder.py` |
| 6. Names | After words like "my name is", names from a list are compared with the lips, sound by sound | `pipeline/names.py`, `sounds.py`, `sound_match.py`, `models/sound_units.py` |
| 7. Label | Agreement and lip evidence give an estimated chance for every word | `pipeline/transcript_generator.py` |
| 8. Show and export | The screen, the player and reports | `ui/`, `forensic/report_generator.py` |

Long speech is cut at pauses into parts of at most 9 seconds, because the networks accept at most 20.

### Why these models?

Word error rates on LRS3 as published. Lower is better.

| Model | Error rate | Decision |
|---|---|---|
| [AV-HuBERT Large](https://github.com/facebookresearch/av_hubert) | 28.6% (LRS3 labels only) | Not used. More errors, and it depends on an old framework |
| [Auto-AVSR](https://github.com/mpc001/auto_avsr) | 19.1% | **Used.** Steady on every test, small 8-bit version available |
| [VALLR](https://github.com/MarshallT-99/VALLR) | 18.7% | Not used. Needs a text-generating LLM, which may invent words |
| [FLARE Large](https://github.com/jxzhanggg/FLARE) with its small decoder | 15.9% | **Used** as the second reader. It also looks at the whole face |
| FLARE with a 7-billion LLM | 13.2% | Not used. Needs about 5 GB of memory, and the LLM may invent words |

On our clips Auto-AVSR alone made 13% (TED) and 26% (BBC) word errors, FLARE alone 26% and 24%, and both together 12% and 23%. An
English language model was tested as well. It did not lower the error rate, so it was left out.

The models run with ONNX Runtime instead of PyTorch. The 8-bit files are about four times smaller, which is what makes free hosting possible.
PyTorch is used in `training/`: for the part that reads names (`sound_units.py`), and for a smaller lip reader that you can train yourself.

### What the labels mean

`evaluation/calibrate.py` compares the evidence for each word with the truth on 47 clips (487 words), always judging a clip with a fit that never
saw it:

| Label | Share that was right | Words |
|---|---|---|
| Recognised | 93% | 334 |
| Uncertain | 69% | 124 |
| Unintelligible | 38% | 29 |

A word is never called recognised while another candidate, such as "b" against "p", is still a serious rival. In command mode the labels rest on only
60 words, so treat them as rough.

These numbers come from clear, front-facing clips. On other video, trust them less.

## Test it on your own videos

```bash
python -m evaluation.evaluate labels.csv --out outputs/eval       # labels.csv: file,text,set,speaker,mode
python -m evaluation.calibrate outputs/eval/clips.json            # refit the labels
python -m evaluation.benchmark labels.csv                         # small, blurry, dark, slow and compressed versions
python -m pytest                                                  # 73 automatic tests (pip install pytest)
```

LRW, LRS2 and LRS3 have their own access conditions. Check them before downloading, and never pass the data on.

## Limits

- English only. Other languages produce English words that were never said.
- A turned head, a small face, darkness or a covered mouth lower the accuracy. The app reports what it can measure. A hand in front of the
  mouth is often not detected as such, but in tests most words read from it were marked uncertain or unintelligible.
- Chewing, laughing or silent mouthing can look like speech.
- People from different camera shots are grouped by background and clothes. Check the pictures before reading.
- File information does not prove that a video is authentic, and the app does not look for deepfakes.
- Lip reading can reveal private conversations. Use it only with permission or a legal basis. Recording or analysing people secretly is illegal in
  many places.

Thanks to everyone whose work this builds on, listed in [NOTICE.md](NOTICE.md).

## Author

**Huzaifa Siddiqui**, AIML Engineer

[![GitHub](https://img.shields.io/badge/GitHub-huzaifasddiquii-181717?logo=github)](https://github.com/huzaifasddiquii)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Huzaifa%20Siddiqui-0A66C2?logo=linkedin)](https://www.linkedin.com/in/huzaifa-siddiqui-393b08247)
