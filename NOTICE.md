# Licences of the parts this project uses

**The pretrained lip-reading weights are for research and other non-commercial use only. That makes the whole app non-commercial.**

| Part | Made by | Licence |
|---|---|---|
| Auto-AVSR model | Pingchuan Ma and others, Imperial College London ([code](https://github.com/mpc001/auto_avsr)) | Code Apache 2.0. Weights trained on LRS3: research and non-commercial use |
| Auto-AVSR 8-bit ONNX files | [msanvido/lipreader](https://github.com/msanvido/lipreader) | As above |
| `assets/autoavsr_units.txt`, `autoavsr_spm.model`, `mean_face.npy` | Auto-AVSR repository | Apache 2.0 |
| FLARE Large model | Jing-Xuan Zhang and others ([code](https://github.com/jxzhanggg/FLARE), [paper](https://arxiv.org/abs/2610.19559)) | Code MIT. Weights CC BY-NC 4.0 according to the ONNX release |
| FLARE 8-bit ONNX files | [sloemo01/thin-stt](https://github.com/sloemo01/thin-stt) | As above |
| `assets/flare_dict.txt`, `flare_spm.model` | FLARE repository | MIT |
| Part of `assets/first_names.txt` and `surnames.txt` | [Faker](https://github.com/joke2k/faker), [getindianname](https://github.com/TechUX/getindianname) | MIT |
| | [indian-names](https://github.com/ByteBaker/indian-names) | BSD 3-Clause |
| Indian surnames and how common they are | [instate](https://github.com/appeler/instate): Atul Dhingra, Gaurav Sood and Rajashekar Chintalapati, counted in the electoral rolls of India. Only surnames and their number, no people | MIT |
| `assets/sound_units.npz` | Trained for this project from the last layer of Auto-AVSR, on clips of CREMA-D, GRID and public research demo pages, without any names of the people in them | Non-commercial, like the Auto-AVSR weights |
| Western names in `assets/spoken.txt` | [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) | BSD 2-Clause |
| YuNet face detector | [OpenCV Zoo](https://github.com/opencv/opencv_zoo) | MIT |
| MediaPipe Face Landmarker | [Google](https://ai.google.dev/edge/mediapipe) | Apache 2.0 |
| `assets/silent_sentence.json` | Measured from [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D): Cao and others, 2014. The average face shape of 26 people and the movement of one sentence | Open Database License |
| `assets/example_conversation.mp4`, `tests/data/grid_lrwp9a.mpg` | GRID corpus: Cooke, Barker, Cunningham and Shao, JASA 120(5), 2006 ([Zenodo](https://zenodo.org/records/3625687)) | CC BY 4.0. The conversation was put together from three clips |

The weights are not in this repository. The app downloads them from the releases above and checks each file's SHA-256 fingerprint.
