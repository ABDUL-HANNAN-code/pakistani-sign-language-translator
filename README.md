# Pakistani Sign Language (PSL) Translator

A webcam app that watches your hand, recognises Pakistani Sign Language signs, and shows them as text and speaks them aloud. It needs no gloves, sensors or special camera. It stores no video: only hand-landmark numbers are ever saved.

*AI course project, Air University Islamabad. This is the implementation of `PROJECT-PROPOSAL.docx`.*

```
Webcam ──► MediaPipe Hands ──► Normalise ──┬─► Random Forest (one frame, static signs) ──┐
(OpenCV)   21 landmarks/hand   wrist-centred│                                              ├─► Text on screen
                               size-scaled  └─► LSTM (30 frames, moving signs) ───────────┘   + speech (TTS)
```

---

## 1. Setup (Windows, PowerShell)

Use Python 3.10, 3.11 or 3.12. It was tested on Python 3.10 and Windows 11.

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

* `requirements-lock.txt` lists the exact versions that were tested together. Use it if a newer package breaks something: `pip install -r requirements-lock.txt`.
* The first time hand tracking starts, MediaPipe's official hand model (`hand_landmarker.task`, about 8 MB) is downloaded once into `cache/`. After that everything runs offline.
* Do **not** also install `opencv-python`. MediaPipe brings `opencv-contrib-python`, and having two OpenCV packages breaks the video window.

## 2. The workflow, step by step

| Step | Command | Proposal section |
|---|---|---|
| 1. Choose the signs | edit `VOCABULARY` in `psl/config.py` | §4, §7 |
| 2. Record data | `python collect_data.py --person A` | §7 |
| 3. Check progress | `python dataset_summary.py` | §7 |
| 4. Train both models and test on an unseen person | `python train.py` | §6, §8 |
| 5. More evaluation | `python evaluate.py --cv` | §8 |
| 6. Live demo | `python translate.py` | §5, §12 |

### Step 1: Choose the signs

`psl/config.py` holds the vocabulary. It has 12 signs: 8 static Urdu letters (Alif, Bay, Jeem, Daal, Ray, Seen, Kaaf, Meem) and the 4 words from the proposal (Salaam, Shukriya, Haan, Nahi). Each sign is marked `static` (hand shape held still) or `dynamic` (the sign moves).

> **Check the letters against a PSL reference** (for example the PSL dictionary at psl.org.pk) before recording. Keep only letters whose PSL hand shape does not move. If one turns out to move, swap it for another letter or mark it `dynamic`. Everything else adapts automatically.

### Step 2: Record data

Use anonymous person IDs, never names. The proposal's plan is the author plus three friends for training and one more person for testing:

```powershell
python collect_data.py --person A      # author
python collect_data.py --person F1     # friend 1
python collect_data.py --person F2     # friend 2
python collect_data.py --person F3     # friend 3
python collect_data.py --person X      # the unseen test person
```

* By default each person records **40 samples of every sign**. With 5 people that is about **200 per sign** and roughly 2,400 samples in total, the size the proposal plans for.
* **Only 4 people?** That works too: 3 people for training and the 4th as the unseen tester. Use `--samples 50` so each sign still gets about 200 samples. Give the 4th person the ID `X` so a plain `python train.py` holds them out, or use `python train.py --test-person F3`.
* **Vary the conditions** (proposal §7). Record a few extra short sessions with tags, so the report can show accuracy per condition:
  ```powershell
  python collect_data.py --person A --lighting dim --distance far --samples 10
  python collect_data.py --person X --lighting bright --distance near --samples 10
  ```
* Record only some signs with `--signs salaam haan`.
* **In the window:** press `SPACE` to start a sign. A big **3 → 2 → 1** countdown appears in the middle of the screen so you can get into position. Samples then record automatically: 30 frames (about 1 second) while the red bar fills, then a 1-second rest before the next one. `SPACE` pauses, `R` deletes the last sample so you can redo it, `N` skips to the next sign and `Q` quits. Every sample is saved immediately, so quitting never loses finished work.
* **Static sign:** hold the shape still while the bar fills. **Moving sign:** do the whole movement while the bar fills.
* If the hand is lost for more than 3 frames, that sample restarts on its own.

### Step 3: Check progress

```powershell
python dataset_summary.py
```
This shows samples per sign and person, progress towards about 200 per sign, and the mix of recording conditions.

### Step 4: Train and test on an unseen person

```powershell
python train.py                    # holds out person X
python train.py --test-person F2   # or hold out someone else
python train.py --augment 2        # optional: add jittered copies of the training samples
```

Both models train on the same people. Person X is used **only** for the final test. X is never used for training, for early stopping, or for choosing the hybrid's threshold, and the code refuses to run if X leaks into training. The models are saved to `models/` and the report goes to `reports/heldout_X/`:

| File | What it shows |
|---|---|
| `results.md` | Summary table: accuracy, macro F1, static vs moving signs, latency, training time. Also per-sign precision/recall/F1, accuracy by lighting and distance, and the weakest signs |
| `confusion_*.png` / `.csv` | Which signs get mistaken for which |
| `per_sign_*.csv` | Per-sign precision, recall, F1 and support |
| `model_comparison.png` | Bar chart comparing the three models |
| `lstm_training_curve.png` | LSTM loss and accuracy per epoch |
| `metrics.json` | Every number, for your own tables |

### Step 5: More evaluation

```powershell
python evaluate.py --cv            # leave-one-person-out: every person takes a turn as the unseen tester
python evaluate.py --person X2     # test the saved models on a new person recorded later
```
`--cv` retrains for every person and reports mean ± standard deviation in `reports/cv/results.md`. This is the strongest evidence of how the system does on new hands. `--person` refuses anyone the saved models were trained on.

### Step 6: Live demo

```powershell
python translate.py                     # hybrid (default)
python translate.py --model lstm        # or random_forest
python translate.py --no-speech         # start muted
```

| Key | Action |
|---|---|
| `M` | switch model: Hybrid → LSTM → Random Forest |
| `S` | speech on/off |
| `C` | clear the sentence |
| `BACKSPACE` | delete the last word |
| `Q` | quit |

The screen shows the current sign with its confidence and the model that produced it, the top 3 guesses, the confirmed words so far, FPS, and tracking and model time. When the app closes it saves the session's FPS and timings to `reports/live_sessions/`, for the "frames per second" row of the evaluation table.

**Optional final model for the presentation:** after reporting the honest unseen-person numbers, `python train.py --all-data` trains on everyone, so the demo model has seen the most hands. It cannot be scored on an unseen person, so report the numbers from Step 4 or 5, not from this model.

---

## 3. How it works

### Features (proposal §5)

MediaPipe returns 21 points per hand, each with x, y and z. For every frame:

```
p_i' = (p_i − p_wrist) / ‖ p_ref − p_wrist ‖        p_ref = landmark 9 (base of the middle finger)
```

* **Centring on the wrist** means the hand's position in the frame does not matter.
* **Dividing by hand size** means near and far hands look the same.
* **Left hands are mirrored** (`MIRROR_LEFT_HAND`), so left- and right-handed signers produce the same numbers.

This gives **63 numbers per frame**, which is the Random Forest's input.

The LSTM reads **30 frames × 66 numbers**: the 63 above plus 3 that describe how the wrist travelled since the window started (x and y movement, and change in hand size for moving toward or away from the camera). Wrist-centring alone would erase the hand's path, and many word signs, such as Salaam, are mostly a path rather than a hand shape.

### Models (proposal §6)

| | Random Forest | LSTM |
|---|---|---|
| Input | one frame (63 numbers) | 30 frames (30 × 66) |
| Training rows | every frame of every training sample | one sequence per sample |
| Test input | one frame per test sample (the middle frame) | the whole sample |
| Architecture | 150 trees, balanced class weights | LSTM 64 → Dropout 0.3 → LSTM 64 → Dropout 0.3 → Dense 64 → softmax |
| Overfitting control | min 2 samples per leaf | dropout and early stopping. Validation data comes from the training people only |

**Hybrid** (proposal §6, "how the comparison stays fair", last point): a motion score measures how much the hand moves or changes shape across the window. A still hand goes to the Random Forest, which chooses among static signs. A moving hand goes to the LSTM, which chooses among moving signs. The motion cut-off is learned from the training people's static and moving samples. The reports score all three, so you can explain which works better and why.

### Live app (proposal §5, §11)

* **Single-hand mode** and a clear **"No hand detected"** message (risk table).
* Short tracking dropouts (up to 3 frames) are bridged. Longer ones clear the window, so stale motion is never used.
* A word is **confirmed** only after it wins **8 predictions in a row at ≥ 70% confidence**. Holding a sign does not repeat it, and the same word is not repeated within 2.5 s. You can tune this with `--threshold` and `--stable`.
* **Speech is only for confirmed words.** On Windows each word's audio is rendered once with the offline pyttsx3 voice and cached in `cache/tts/`, so it plays instantly. This is the risk table's "cache audio for each word".

Measured on the development laptop (CPU only): hand tracking takes about 12 ms per frame, the Random Forest about 6 ms per prediction and the LSTM about 2–3 ms. The app runs at the webcam's full frame rate.

### Data format and privacy (proposal §7)

```
data/landmarks/<person>/<sign>/<date-time>_<lighting>_<distance>.csv
```
One row is one video frame of one sample, with these columns: `sample_id, person, sign, lighting, distance, handedness, frame, x0, y0, z0, …, x20, y20, z20`. x and y are pixel positions in the mirrored webcam image, and z is MediaPipe's relative depth. Raw numbers are stored and normalisation happens at training time, so the dataset stays reusable for other experiments (proposal §12). **No images, video, faces or names are stored.**

---

## 4. Project structure

```
collect_data.py      record landmark samples from the webcam
dataset_summary.py   samples per sign / person / condition
train.py             train RF + LSTM, test on the unseen person, write reports
evaluate.py          leave-one-person-out CV, or test saved models on a new person
translate.py         the live translator
psl/
  config.py          vocabulary, paths and every tunable constant
  camera.py          webcam / video-file input
  hand_tracking.py   MediaPipe wrapper (old and new MediaPipe APIs), skeleton drawing
  features.py        normalisation, LSTM features, motion score, augmentation
  dataset.py         CSV writing/loading, person-based split, count tables
  models.py          Random Forest, LSTM, hybrid, save/load
  training.py        trains both models on the same data
  evaluation.py      metrics, plots, markdown reports
  live.py            rolling window, live predictor, confirmation logic, FPS meter
  speech.py          cached offline text-to-speech
  ui.py              OpenCV drawing helpers
tests/               automated tests (python -m pytest)
data/landmarks/      your recorded dataset (created by collect_data.py)
models/              trained models (created by train.py)
reports/             evaluation reports (created by train.py / evaluate.py / translate.py)
cache/               downloaded hand model and cached speech audio
```

## 5. Tests

```powershell
python -m pytest
```
There are 20 tests, covering the feature maths (position, size and mirroring invariance), saving and loading data, the person split, the recorder's countdown/redo/next-sign logic, the confirmation logic, and a full train → evaluate → live-predict run. The whole suite takes about 1 minute.

> The tests use **synthetic, made-up hand data** (`tests/synthetic.py`) only to prove the code works. Those numbers say nothing about PSL. **Never report them.** All real results must come from your own recordings.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open camera 0` | Close Zoom, Teams or other camera apps. Try `--camera 1`. |
| Hand often "not detected" | Face a light source, use a plain background, and keep the whole hand in the frame. |
| Wrong or flickering words | Raise `--threshold 0.8` or `--stable 12`. Check the confusion matrix and re-record the weak signs (proposal §11). |
| Moving signs recognised as letters | Use `--model lstm` or check that the sign is marked `dynamic` in `psl/config.py`. |
| No sound | Check the Windows volume and that a Windows voice is installed (Settings → Time & language → Speech). |
| Window does not appear / `cv2` errors | `pip uninstall opencv-python opencv-python-headless`, then `pip install --force-reinstall opencv-contrib-python`. |
| Many lines of MediaPipe log text | These are hidden by default. Set `PSL_VERBOSE=1` to see them when debugging. |

## 7. Limitations and future work (proposal §4, §13)

The system recognises a single sign from a single hand. It does not yet handle full sentences, two-handed signs or facial expressions, and it has no Urdu voice output or mobile version. These are listed as future work in the proposal. Signs that look alike are kept apart mainly by keeping the vocabulary small, and the confusion matrix shows where that is not enough.
