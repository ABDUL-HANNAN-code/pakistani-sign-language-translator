"""Text-to-speech output (proposal sections 5 and 11).

Risk table: "Speech lags behind the prediction -> speak only confirmed predictions
and cache audio for each word". On Windows every word is rendered to a WAV file
once (with the offline pyttsx3 voice) and then played instantly with winsound.
Elsewhere pyttsx3 speaks from a background thread so the video never freezes.
"""

from __future__ import annotations

import hashlib
import queue
import re
import sys
import threading
from pathlib import Path

from . import config

RATE = 165   # words per minute


class Speaker:
    def __init__(self, phrases: dict[str, str], enabled: bool = True, cache_dir: Path = config.CACHE_DIR / "tts"):
        """phrases: sign key -> text to say. enabled=False starts muted (toggle with toggle())."""
        self.phrases = dict(phrases)
        self.enabled = enabled
        self.backend = "none"
        self._files: dict[str, Path] = {}
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        try:
            import pyttsx3  # noqa: F401
        except ImportError:
            print("  ! pyttsx3 is not installed - speech output disabled (pip install pyttsx3)")
            self.enabled = False
            return
        if sys.platform == "win32":
            try:
                self._files = self._render_cache(Path(cache_dir))
                self.backend = "cached-wav"
                return
            except Exception as exc:
                print(f"  ! Could not pre-render speech ({exc}); speaking live instead")
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self.backend = "pyttsx3"

    def _render_cache(self, cache_dir: Path) -> dict[str, Path]:
        import pyttsx3

        cache_dir.mkdir(parents=True, exist_ok=True)
        engine = pyttsx3.init()
        engine.setProperty("rate", RATE)
        voice = str(engine.getProperty("voice"))
        files, pending = {}, False
        for key, text in self.phrases.items():
            digest = hashlib.md5(f"{text}|{voice}|{RATE}".encode()).hexdigest()[:10]
            path = cache_dir / f"{re.sub(r'[^A-Za-z0-9_-]', '_', key)}_{digest}.wav"
            if not path.exists() or path.stat().st_size == 0:
                engine.save_to_file(text, str(path))
                pending = True
            files[key] = path
        if pending:
            engine.runAndWait()
        engine.stop()
        missing = [k for k, p in files.items() if not p.exists() or p.stat().st_size == 0]
        if missing:
            raise RuntimeError(f"no audio produced for {missing}")
        return files

    def _worker(self) -> None:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", RATE)
        while True:
            text = self._queue.get()
            if text is None:
                break
            while not self._queue.empty():      # skip stale words, say only the newest
                newer = self._queue.get_nowait()
                if newer is None:
                    return
                text = newer
            engine.say(text)
            engine.runAndWait()

    def say(self, key: str) -> None:
        if not self.enabled or self.backend == "none":
            return
        if self.backend == "cached-wav":
            import winsound

            path = self._files.get(key)
            if path is not None:
                winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        else:
            self._queue.put(self.phrases.get(key, key))

    def toggle(self) -> bool:
        if self.backend != "none":
            self.enabled = not self.enabled
        return self.enabled

    def close(self) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=1.0)
