"""Project-wide settings: paths, sign vocabulary and tuning constants.

Edit the VOCABULARY list below to change which signs the system learns.
Everything else (collection, training, the live app) reads from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "landmarks"      # recorded landmark CSVs (no video)
MODELS_DIR = ROOT / "models"                # trained models + metadata.json
REPORTS_DIR = ROOT / "reports"              # evaluation reports and plots
CACHE_DIR = ROOT / "cache"                  # cached speech audio, MediaPipe model file


# ---------------------------------------------------------------------------
# Sign vocabulary (proposal section 7: 10 to 15 signs)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Sign:
    key: str        # short id used in file names and model labels
    label: str      # text shown on screen
    kind: str       # "static" (hand shape held still) or "dynamic" (sign moves)
    meaning: str    # English meaning, for the report and README
    spoken: str = ""  # what text-to-speech says; defaults to `label`

    @property
    def speech_text(self) -> str:
        return self.spoken or self.label


# Static letters: pick Urdu-alphabet letters whose PSL hand shape does NOT move.
# Check each one against a PSL reference (for example the PSL dictionary at
# psl.org.pk) before recording, and swap any letter that turns out to move.
# Common words: the four words named in the proposal.
VOCABULARY: list[Sign] = [
    Sign("alif",     "Alif",     "static",  "Urdu letter alif"),
    Sign("bay",      "Bay",      "static",  "Urdu letter bay"),
    Sign("jeem",     "Jeem",     "static",  "Urdu letter jeem"),
    Sign("daal",     "Daal",     "static",  "Urdu letter daal"),
    Sign("ray",      "Ray",      "static",  "Urdu letter ray"),
    Sign("seen",     "Seen",     "static",  "Urdu letter seen"),
    Sign("kaaf",     "Kaaf",     "static",  "Urdu letter kaaf"),
    Sign("meem",     "Meem",     "static",  "Urdu letter meem"),
    Sign("salaam",   "Salaam",   "dynamic", "Hello / peace be upon you", spoken="Assalam o Alaikum"),
    Sign("shukriya", "Shukriya", "dynamic", "Thank you"),
    Sign("haan",     "Haan",     "dynamic", "Yes"),
    Sign("nahi",     "Nahi",     "dynamic", "No"),
]

SIGN_KINDS = ("static", "dynamic")


def sign_by_key(key: str) -> Sign:
    for sign in VOCABULARY:
        if sign.key == key:
            return sign
    raise KeyError(f"'{key}' is not in the vocabulary. Known signs: {', '.join(s.key for s in VOCABULARY)}")


# ---------------------------------------------------------------------------
# Data collection (proposal section 7)
# ---------------------------------------------------------------------------
# ~200 samples per sign in total, spread over ~5 people -> ~40 per person per sign.
TARGET_SAMPLES_PER_SIGN = 200
DEFAULT_SAMPLES_PER_SESSION = 40
PERSON_IDS_EXAMPLE = ("A", "F1", "F2", "F3", "X")   # author, three friends, unseen tester
DEFAULT_TEST_PERSON = "X"
LIGHTING_TAGS = ("normal", "dim", "bright")
DISTANCE_TAGS = ("mid", "near", "far")

SEQUENCE_LENGTH = 30        # frames per sample (about one second of webcam video)
MAX_MISSING_FRAMES = 3      # gaps up to this long are filled with the last seen hand
PAUSE_BETWEEN_SAMPLES = 1.0 # seconds of rest between recordings (time to reset the hand)
GET_READY_SECONDS = 3.0     # 3-2-1 countdown after SPACE (before the first sample of a sign, and after a pause)

# ---------------------------------------------------------------------------
# Hand tracking and features (proposal section 5)
# ---------------------------------------------------------------------------
NUM_LANDMARKS = 21
WRIST = 0
REFERENCE_LANDMARK = 9      # base of the middle finger: wrist -> landmark 9 is the size reference
FRAME_FEATURES = NUM_LANDMARKS * 3          # 63 numbers per frame (Random Forest input)
TRAJECTORY_FEATURES = 3                     # wrist movement since the window started
SEQUENCE_FEATURES = FRAME_FEATURES + TRAJECTORY_FEATURES   # 66 numbers per frame (LSTM input)
MIRROR_LEFT_HAND = True     # flip left hands so left- and right-handed signers look the same
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

# ---------------------------------------------------------------------------
# Models (proposal section 6)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
RF_TREES = 150              # more trees barely help but slow down every live frame
RF_EVAL_FRAME = SEQUENCE_LENGTH // 2   # the single frame the Random Forest sees per test sample
LSTM_UNITS = 64
LSTM_DROPOUT = 0.3
LSTM_EPOCHS = 150
LSTM_BATCH_SIZE = 32
LSTM_PATIENCE = 15          # early stopping
LSTM_VALIDATION_SHARE = 0.15  # taken from the TRAINING people only

# ---------------------------------------------------------------------------
# Live translator (proposal sections 5 and 11)
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.70   # below this the app shows "unsure" instead of a word
STABLE_PREDICTIONS = 8        # same word this many times in a row -> confirmed
REPEAT_COOLDOWN_SECONDS = 2.5 # don't confirm/speak the same word again within this time
TRANSCRIPT_MAX_WORDS = 10
