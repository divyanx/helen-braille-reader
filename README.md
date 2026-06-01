# Helen — Real-time Braille Recognition

Helen is an accessibility app that scans physical Braille with a phone camera and
reads it aloud, with conversational Q&A about the page. Built for blind and
low-vision users, with a sighted mode for teachers and parents.

<p align="center"><em>Point the camera → hear it read → ask questions about it.</em></p>

## Highlights

- **Hybrid recognition** — a YOLOv8 Braille-cell detector + a classical dot-grid
  reader, auto-selected per image (printed/high-contrast vs. embossed).
- **On-device framing guidance** — spoken cues, earcons, and Core Haptics guide
  blind users to align the camera; multi-frame consensus capture cancels noise.
- **Language-model assist** — light, mini-model correction of recognition output
  and a readability gate (says "not clearly readable" instead of voicing noise).
  The LLM never reads dots; it only cleans already-recognized text.
- **Voice conversation** — ask questions about the scanned page; answers spoken
  back, auto-send on pause.
- **Accessibility-first** — full VoiceOver / refreshable-Braille-display support,
  adjustable speech rate, large targets, and a one-tap sighted mode.
- **Apple-Intelligence-style overlay** — recognized cells highlighted in a
  gradient on the captured page.

## Architecture

```
iPhone app (SwiftUI)                 Backend (FastAPI, Python)
  camera + Vision framing      →     /recognize      hybrid detector + decoder
  multi-frame burst            →     /recognize_multi  per-cell consensus voting
  speech / haptics / overlay   ←     /correct        LLM cleanup (mini model)
  voice Q&A                    ↔     /chat           grounded on recognized text
```

The detector emits one of 64 dot-pattern classes (`int("d1d2d3d4d5d6", 2)`); a
shared decoder maps cells → English text. Any newly trained detector with the
same convention drops in via one environment variable — no app changes.

## Backend

```bash
cd backend
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
# optional LLM features (correction + Q&A): point at any OpenAI-compatible API
export OPENROUTER_API_KEY=...        # or OPENAI_API_KEY / LLM_API_KEY
./.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
```

To run a custom-trained detector instead of the default:
```bash
export BRAILLE_WEIGHTS=/path/to/best.pt   # same 64-class convention
```

## iOS app

```bash
cd ios
brew install xcodegen && xcodegen generate
open BrailleVision.xcodeproj   # set your signing team, then Run
```
Set the backend URL in the app's **Settings** (LAN IP for a device, `localhost`
for the Simulator).

## Training a better detector

`backend/train/` contains a full pipeline: a realistic **synthetic Braille
generator** (photometric embossed dots, perspective/all-angles, lighting, paper
textures, surfaces/tables, surrounding-text distractors, full pages → single
characters) plus real-data conversion (Angelina, DSBI) and a GPU training script.

```bash
cd backend/train
./run_all.sh /data/braille 15000 yolo11m 1024 16 80
```
Or open `train_braille_A100.ipynb` in Colab (Drive checkpointing + resume).

## Tech stack

- **iOS**: SwiftUI, AVFoundation, Vision, Core Haptics, AVSpeech, SFSpeechRecognizer
- **Backend**: FastAPI, Ultralytics YOLO, OpenCV, Pillow
- **LLM**: any OpenAI-compatible endpoint (correction + Q&A only)

## Attribution

- Braille detector: [snoop2head/yolov8m-braille](https://huggingface.co/snoop2head/yolov8m-braille) (MIT)
- Datasets for training: Angelina, [DSBI](https://github.com/yeluo1994/DSBI)
- Classical reader, synthetic generator, decoder, app, and backend: original to this project.

## License

MIT
