"""Pakistani Sign Language (PSL) translator: webcam hand landmarks -> sign -> text and speech."""

import os

# MediaPipe >= 1.0 imports TensorFlow as soon as it loads, so this must be set
# before anything else is imported to keep TensorFlow's start-up messages quiet.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

__version__ = "1.0.0"
