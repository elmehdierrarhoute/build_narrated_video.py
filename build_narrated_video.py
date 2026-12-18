#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# python build_narrated_video.py job.txt

"""build_narrated_video.py — assemble a narrated short video from a script.

Pipeline
--------
1.  Read all six inputs from one job file (key: value per line): format
    (S=9:16 / N=16:9), gender (m/f), text file, background video, main
    overlay image, logo image. Pass the job file's path as the sole CLI
    argument, or omit it to be prompted for the path once.
2.  Validate every path, probe the background with ffprobe and enforce the
    chosen aspect ratio (hard failure on mismatch).
3.  Strip the section marker (§, U+00A7) from the script, synthesise
    narration with edge-tts (en-HK-SamNeural / en-HK-YanNeural) and capture
    the TTS word-boundary events.
4.  Decode the MP3 to flat PCM WAV ONCE. The duration probe, the alignment
    pass and the final mux all read that same file, so every timing
    decision lives on the exact timeline the viewer hears — the MP3
    decoder-priming drift that used to push captions out of sync cannot
    occur.
5.  Re-time every word against the DECODED audio with a local Whisper model
    (word_timestamps=True). Backends are tried in order: stable-ts,
    faster-whisper, openai-whisper — all optional installs. Without any of
    them the TTS boundaries are used, calibrated against the measured
    leading silence of the WAV.
6.  T_overlay = start time of the first word at/after the § position;
    if § is absent or sits after the last word, the overlay stays for the
    whole narration.
7.  Group the timed words into dynamic 1-3 word caption cards (sentence
    punctuation, speech pauses and size ceilings break groups), snap every
    window onto the TARGET_FPS frame grid (starts round down, ends round
    up, overlap-guarded) and rasterise the cards with Pillow in heavy
    display type with a thick black outline. Captions are only created for
    words spoken at/after T_overlay, so they start exactly when the
    overlay image is gone.
8.  Composite everything in ONE ffmpeg pass (graph submitted via
    -filter_complex_script): background normalised to a constant
    TARGET_FPS frame rate, cut to the narration length, centred overlay
    with an `enable` time window, corner logo, centred caption cards,
    narration WAV as the audio track. The SPEED_FACTOR speed-up is applied
    last (picture and audio together) and the output frame rate is
    re-locked afterwards — hard CFR, frame-accurate caption switches.
9.  Whatever background footage remains after T_audio REPLACES the original
    background file (same name, same folder, normal speed), so the part that
    was used is cut away every run. If nothing remains, the original is left
    untouched.
10. Print the total time the run took, then wait for Enter so the window
    stays open (use --no-pause to skip the wait).

Requirements
------------
    Python 3.8+
    pip install edge-tts pillow pyautogui
    optional, recommended for sample-accurate sync:
        pip install faster-whisper        (or openai-whisper / stable-ts)
    ffmpeg + ffprobe + ffplay on PATH (4.4+ recommended)

Example
-------
    python build_narrated_video.py job.txt

    # job.txt:
    format: S
    gender: f
    text: script.txt
    background: bg.mp4
    overlay: cover.png
    logo: logo.png
    output_dir: out
    whisper: true        # optional, default true — set false (or pass
                         # --no-whisper) to use the calibrated TTS
                         # boundaries only

Environment overrides
---------------------
    CAPTION_FONT   path to any heavy .ttf (e.g. Montserrat-ExtraBold.ttf)
    WHISPER_MODEL  tiny | base | small | medium | large-v3   (default: base)
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import logging
import math
import os
import re
import shutil
import string
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if sys.version_info < (3, 8):  # pragma: no cover
    sys.stderr.write("Python 3.8 or newer is required.\n")
    raise SystemExit(2)

try:
    import edge_tts
    import pyautogui
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError as exc:  # pragma: no cover
    sys.stderr.write(
        f"Missing Python dependency: {exc.name}\n"
        "Install everything with:\n    pip install edge-tts pillow pyautogui\n"
    )
    if "--no-pause" not in sys.argv:
        try:
            input("\nPress Enter to close this window...")
        except (EOFError, KeyboardInterrupt, OSError):
            pass
    raise SystemExit(2)

# ─────────────────────────────── configuration ────────────────────────────────

# ── SPEED ──────────────────────────────────────────────────────────────────
# The finished video (picture, narration, captions) is sped up by this factor
# as the last step before delivery. 1.0 = normal speed, 1.3 = 30% faster.
SPEED_FACTOR = 1.2
# ───────────────────────────────────────────────────────────────────────────

# ── FRAME RATE ──────────────────────────────────────────────────────────────
# Hard constant-frame-rate lock for the delivered file. Caption windows are
# snapped onto this exact grid (see build_caption_cards) and the filter
# graph normalises the background to it before any `enable` window is
# evaluated — that is what makes the sync frame-accurate instead of
# "roughly right". 30 is the sweet spot for TikTok/Reels/Shorts; 60 works
# identically at twice the encode cost.
TARGET_FPS = 30
# ───────────────────────────────────────────────────────────────────────────

# ── CAPTURE ─────────────────────────────────────────────────────────────────
# After the main video is rendered, its first frame is shown in a borderless
# ffplay window at the top-left of the screen and grabbed with pyautogui (that
# window region only), then saved as CAPTURE.png in the output folder. Raise the delay if the window needs longer to appear.
CAPTURE_NAME = "CAPTURE"
CAPTURE_DELAY_SECONDS = 2.5
# ───────────────────────────────────────────────────────────────────────────

VOICE_BY_GENDER: Dict[str, str] = {"m": "en-HK-SamNeural", "f": "en-HK-YanNeural"}
SECTION_MARKER = "§"                # U+00A7, never spoken; first one = the marker

# ── TTS: all-caps normalisation ─────────────────────────────────────────────
# edge-tts's underlying Azure text-normalizer can't tell "typed in caps for
# EMPHASIS" from "a real acronym/initialism" — it resolves that ambiguity by
# spelling every fully-uppercase token out letter by letter. That's what was
# turning "MOM" into "M O M" and "IT"/"US" into spelled-out letters. Anything
# in ALL CAPS is normalised to a normal word (title case) before synthesis
# UNLESS it's listed here, in which case it's left alone so it still gets
# spelled out on purpose. Add to this set for any acronym you actually want
# read letter-by-letter
TTS_ACRONYM_WHITELIST = {
    "NASA", "FBI", "CIA", "CEO", "CFO", "CTO", "DIY", "ASAP", "FAQ",
    "USA", "UK", "EU", "UN", "DNA", "ATM", "GPS", "VIP", "OK",
}

OVERLAY_AREA_RATIO = 0.65           # main overlay covers ~65% of the canvas area
LOGO_SIZE = (405, 240)               # logo canvas is strictly 135 x 80 pixels
LOGO_MARGIN_RIGHT = -125             # pixels to shift the logo left from the right edge

# ── CAPTIONS: dynamic 1-3 word grouping (Reddit/TikTok style) ──────────────
CAPTION_MAX_WORDS = 3              # words per card, tops
CAPTION_MAX_CHARS = 22             # combined text budget per card
NEXT_CARD_DELAY_SECONDS = 0     # delay before the next card is shown (final-video seconds)
CAPTION_BREAK_GAP_SECONDS = 0.1   # a spoken pause this long starts a new card
CAPTION_BREAK_PUNCTUATION = ".!?…" # sentence-final punctuation starts a new card
MIN_CAPTION_SECONDS = 0.1         # readability floor per card (final, post-speed)
CAPTION_LINGER_SECONDS = 0.40      # last card may linger past its final word
CAPTION_START_TOLERANCE = 0.001    # float slack when comparing to T_overlay

# ── CAPTIONS: typography (high-contrast Reddit style) ──────────────────────
CAPTION_FONT_HEIGHT_RATIO = 0.075  # font size as a share of canvas height
CAPTION_FONT_WIDTH_RATIO = 0.10    # ... and of canvas width (landscape safety)
MIN_CAPTION_FONT_SIZE = 34
CAPTION_FILL = (255, 255, 255, 255)
CAPTION_STROKE = (0, 0, 0, 255)
CAPTION_STROKE_RATIO = 0.085       # outline thickness ≈ 8.5 % of the font size
CAPTION_MIN_STROKE = 4             # ... and never thinner than 4 px
CAPTION_UPPERCASE = False          # flip to True for Hormozi-style all-caps

# ── CAPTIONS: atlas packing ─────────────────────────────────────────────────
# Caption cards are packed into a handful of PNG "atlas" sheets instead of
# being kept as hundreds/thousands of separate files. That keeps the number
# of ffmpeg -i inputs (and file handles opened at once) small and constant,
# regardless of how many caption cards a narration produces — see
# render_caption_cards / build_filter_graph.
ATLAS_MAX_H = 4096                 # sheet height budget before starting a new one
ATLAS_INPUT_BASE = 4               # first atlas is ffmpeg input index 4 (see below)

# ── WORD-LEVEL ALIGNMENT (the sync fix) ─────────────────────────────────────
# After TTS the narration is re-transcribed locally with Whisper
# (word_timestamps=True) and every caption window is re-timed against the
# DECODED audio, so what you read is what you hear. Backends are tried in
# order: stable-ts, faster-whisper, openai-whisper. Set the job-file key
# `whisper: false` (or pass --no-whisper) to skip and use the TTS word
# boundaries (silence-calibrated) instead.
WHISPER_MODEL_NAME = "base"        # tiny|base|small|medium|large-v3 (env: WHISPER_MODEL)
WHISPER_LANGUAGE = "en"
WHISPER_MIN_COVERAGE = 0.6         # whisper must time ≥ 60 % of the TTS words

NARRATION_SAMPLE_RATE = 44100      # narration is decoded to PCM at this rate
NARRATION_CHANNELS = 2
SILENCE_NOISE_FLOOR = "-35dB"      # silencedetect settings for the TTS-only
SILENCE_MIN_DURATION = 0.10        # calibration of the fallback boundaries
SILENCE_CALIBRATION_MIN_SHIFT = 0.05
SILENCE_CALIBRATION_MAX_SHIFT = 0.30

BG_AUDIO_VOLUME = 0.25              # used only when mixing background audio
VIDEO_CODEC_ARGS = ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
AUDIO_CODEC_ARGS = ["-c:a", "aac", "-b:a", "128k"]
# The tail export is leftover raw footage, not the delivered/composited
# clip — it only needs a real re-encode when the source's own frame rate
# doesn't already match TARGET_FPS (see export_tail). When that re-encode
# does happen, near-lossless quality isn't the point, so it uses a much
# faster preset than the main composite.
TAIL_VIDEO_CODEC_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
TAIL_MIN_SECONDS = 0.10             # shorter remainders are not exported
FONT_ENV_VAR = "CAPTION_FONT"       # point this at any bold .ttf to override

FFMPEG_BIN = shutil.which("ffmpeg")
FFPROBE_BIN = shutil.which("ffprobe")
_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

log = logging.getLogger("narrated-video")

# ─────────────────────────────── data model ───────────────────────────────────


class PipelineError(Exception):
    """Fatal, user-facing pipeline error (reported without a traceback)."""


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float
    has_audio: bool
    fps: float


@dataclass
class WordTiming:
    text: str
    start: float
    end: float
    char_index: Optional[int] = None   # position of the word inside spoken text


@dataclass
class CaptionCard:
    text: str
    start: float
    end: float
    # Placement inside its atlas sheet, filled by render_caption_cards.
    # atlas_index is None for a blank/skipped card.
    atlas_index: Optional[int] = None
    atlas_x: int = 0
    atlas_y: int = 0
    atlas_w: int = 0
    atlas_h: int = 0


@dataclass
class RunConfig:
    fmt: str            # "s" | "n"
    gender: str         # "m" | "f"
    text_path: str
    bg_path: str
    overlay_path: str
    logo_path: str
    output_dir: Optional[str]
    whisper_align: bool
    mix_bg_audio: bool
    keep_temp: bool
    pause: bool


# ─────────────────────────────── generic helpers ──────────────────────────────


def setup_logging(verbose: bool) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)


def format_elapsed(seconds: float) -> str:
    """Human-readable duration: '8.4 s', '2 min 05.3 s', '1 h 02 min 05.3 s'."""
    seconds = max(0.0, seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    hours, minutes = int(hours), int(minutes)
    if hours:
        return f"{hours} h {minutes:02d} min {secs:04.1f} s"
    if minutes:
        return f"{minutes} min {secs:04.1f} s"
    return f"{secs:.1f} s"


def pause_before_exit(enabled: bool) -> None:
    """Keep the console window open so the final report can be read."""
    if not enabled:
        return
    try:
        input("\nPress Enter to close this window...")
    except (EOFError, KeyboardInterrupt, OSError):
        pass


def require_tools() -> None:
    missing = [name for name, binpath in
               (("ffmpeg", FFMPEG_BIN), ("ffprobe", FFPROBE_BIN)) if not binpath]
    if missing:
        raise PipelineError(
            "Required executable(s) not found on PATH: " + ", ".join(missing)
            + ". Install ffmpeg (it ships ffprobe) from https://ffmpeg.org or via "
              "your package manager, then re-run."
        )
    try:
        out = subprocess.run([FFMPEG_BIN, "-version"],  # type: ignore[list-item]
                             capture_output=True, text=True, timeout=15).stdout
        if out:
            log.info("Using %s", out.splitlines()[0])
    except (OSError, subprocess.SubprocessError):
        pass


def _human_size(num: int) -> str:
    size = float(num)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            return f"{size:,.1f} {unit}"
        size /= 1024.0
    return f"{size:,.1f} GiB"


def _safe_unlink(path: Optional[str]) -> None:
    try:
        if path and os.path.isfile(path):
            os.unlink(path)
    except OSError:
        pass


def unique_output_path(directory: str, base_name: str, ext: str = ".mp4") -> str:
    candidate = os.path.join(directory, base_name + ext)
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{base_name}_{counter}{ext}")
        counter += 1
    return candidate


def _first_positive(*values: Any) -> Optional[float]:
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return None


# ─────────────────────────────── probing (ffprobe) ────────────────────────────


def _stream_rotation(stream: Dict[str, Any]) -> int:
    for side_data in stream.get("side_data_list") or []:
        try:
            return abs(int(float(side_data.get("rotation", 0))))
        except (TypeError, ValueError):
            continue
    try:
        return abs(int(float((stream.get("tags") or {}).get("rotate", 0))))
    except (TypeError, ValueError):
        return 0


def _parse_frame_rate(value: Optional[str]) -> Optional[float]:
    """Parse ffprobe's frame-rate fields, e.g. '30000/1001' or '30/1'."""
    if not value:
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            num, den = float(num), float(den)
            return num / den if den else None
        return float(value)
    except (TypeError, ValueError):
        return None


def probe_video(path: str) -> VideoInfo:
    cmd = [FFPROBE_BIN, "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", path]  # type: ignore[list-item]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        lines = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = lines[-1] if lines else "unknown ffprobe error"
        raise PipelineError(f"ffprobe could not read {path!r}: {detail}")
    data = json.loads(proc.stdout.decode("utf-8", "replace"))
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise PipelineError(f"No video stream found in {path!r}.")
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if width <= 0 or height <= 0:
        raise PipelineError(f"Could not read video dimensions from {path!r}.")
    # Honour rotation metadata (portrait phone footage often stores landscape
    # + a 90° display matrix; ffmpeg auto-rotates on decode, so mirror that
    # here for the aspect-ratio check and canvas math).
    if _stream_rotation(video) % 180 != 0:
        width, height = height, width
    duration = _first_positive(video.get("duration"),
                               (data.get("format") or {}).get("duration"))
    if not duration:
        raise PipelineError(f"Could not determine the duration of {path!r}.")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    fps = (_parse_frame_rate(video.get("avg_frame_rate"))
           or _parse_frame_rate(video.get("r_frame_rate"))
           or float(TARGET_FPS))
    return VideoInfo(width, height, duration, has_audio, fps)


def probe_duration(path: str) -> float:
    cmd = [FFPROBE_BIN, "-v", "error", "-show_entries",  # type: ignore[list-item]
           "format=duration:stream=duration", "-of", "default=nw=1:nk=1", path]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise PipelineError(f"ffprobe failed on {path!r}.")
    best: Optional[float] = None
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        value = _first_positive(line.strip())
        if value and (best is None or value > best):
            best = value
    if best is None:
        raise PipelineError(f"Could not determine the duration of {path!r}.")
    return best


# ─────────────────────────── job-file / CLI inputs ─────────────────────────

_MAX_PROMPT_TRIES = 5

# All six core inputs (plus the optional extras) live in ONE job file
# instead of six separate prompts/flags. Format is simple "key: value" lines:
#
#   format: S
#   gender: f
#   text: script.txt
#   background: bg.mp4
#   overlay: cover.png
#   logo: logo.png
#   output_dir: out          # optional
#   whisper: true            # optional, default true (Whisper re-alignment)
#   mix_bg_audio: false      # optional, default false
#   keep_temp: false         # optional, default false
#
# '#' starts a comment, blank lines are ignored, keys are case-insensitive,
# and relative paths are resolved against the job file's own directory (so a
# job file can be dropped next to its assets and just reference plain
# filenames).

_JOB_REQUIRED_KEYS = ("format", "gender", "text", "background", "overlay", "logo")
_JOB_BOOL_TRUE = {"1", "true", "yes", "y", "on"}
_JOB_BOOL_FALSE = {"0", "false", "no", "n", "off"}


def _prompt_job_path() -> str:
    for _ in range(_MAX_PROMPT_TRIES):
        try:
            raw = input("Job file (path to a .txt with all six inputs): ").strip()
        except EOFError:
            raise PipelineError("Standard input closed — cannot prompt for the job file.")
        raw = raw.strip('"').strip("'")
        if not raw:
            print("  ! Empty path — try again.")
            continue
        path = os.path.abspath(os.path.expanduser(raw))
        if os.path.isfile(path):
            return path
        print(f"  ! File not found: {path}")
    raise PipelineError(f"No usable job file path after {_MAX_PROMPT_TRIES} attempts.")


def _parse_job_file(path: str) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    try:
        raw_text = Path(path).read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise PipelineError(f"Could not read job file {path!r}: {exc}")
    for lineno, raw_line in enumerate(raw_text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise PipelineError(
                f"Job file {path!r}, line {lineno}: expected 'key: value', got {raw_line!r}")
        key, _, value = line.partition(":")
        fields[key.strip().lower()] = value.strip()
    return fields


def _job_bool(fields: Dict[str, str], key: str, default: bool) -> bool:
    raw = fields.get(key)
    if raw is None or raw == "":
        return default
    low = raw.strip().lower()
    if low in _JOB_BOOL_TRUE:
        return True
    if low in _JOB_BOOL_FALSE:
        return False
    raise PipelineError(f"Job file field '{key}' must be a yes/no value, got {raw!r}.")


DEFAULT_JOB_FILE = "1.txt"


def collect_inputs(args: argparse.Namespace) -> RunConfig:
    job_path = args.job_file or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), DEFAULT_JOB_FILE)
    job_path = os.path.abspath(os.path.expanduser(job_path))
    if not os.path.isfile(job_path):
        raise PipelineError(f"Job file does not exist: {job_path}")
    job_dir = os.path.dirname(job_path)
    fields = _parse_job_file(job_path)

    missing = [k for k in _JOB_REQUIRED_KEYS if not fields.get(k)]
    if missing:
        raise PipelineError(
            f"Job file {job_path!r} is missing: {', '.join(missing)}")

    fmt = fields["format"].strip().lower()
    if fmt not in ("s", "n"):
        raise PipelineError(f"Job file field 'format' must be S or N, got {fields['format']!r}.")
    gender = fields["gender"].strip().lower()
    if gender not in ("m", "f"):
        raise PipelineError(f"Job file field 'gender' must be m or f, got {fields['gender']!r}.")

    def _resolve(p: str) -> str:
        p = os.path.expanduser(p.strip())
        if not os.path.isabs(p):
            p = os.path.join(job_dir, p)
        return os.path.abspath(p)

    output_dir_raw = fields.get("output_dir", "").strip()
    output_dir = _resolve(output_dir_raw) if output_dir_raw else None

    return RunConfig(
        fmt=fmt,
        gender=gender,
        text_path=_resolve(fields["text"]),
        bg_path=_resolve(fields["background"]),
        overlay_path=_resolve(fields["overlay"]),
        logo_path=_resolve(fields["logo"]),
        output_dir=output_dir,
        whisper_align=_job_bool(fields, "whisper", True) and not args.no_whisper,
        mix_bg_audio=_job_bool(fields, "mix_bg_audio", False),
        keep_temp=_job_bool(fields, "keep_temp", False),
        pause=not args.no_pause,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="build_narrated_video.py",
        description="TTS narration + word-level Whisper alignment + centred "
                    "1-3 word captions + overlay images composited on a "
                    "background video in a single frame-locked ffmpeg pass.",
        epilog="All six core inputs live in one job file (key: value per line). "
              "Omit JOB_FILE to use '1.txt' next to the script (if present), "
              "otherwise you'll be prompted for its path.",
    )
    parser.add_argument("job_file", nargs="?", metavar="JOB_FILE",
                        help="path to the job file with all inputs "
                             "(defaults to '1.txt' next to the script)")
    parser.add_argument("--no-pause", action="store_true",
                        help="do not wait for Enter before exiting")
    parser.add_argument("--no-whisper", action="store_true",
                        help="skip Whisper re-alignment and use the "
                             "(silence-calibrated) TTS word boundaries instead")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser.parse_args(argv)


# ─────────────────────────────── text & § handling ────────────────────────────


def read_text_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            return fh.read()
    except UnicodeDecodeError:
        for fallback in ("cp1252", "latin-1"):
            try:
                with open(path, "r", encoding=fallback) as fh:
                    text = fh.read()
                log.warning("Text file is not valid UTF-8; decoded as %s.", fallback.upper())
                return text
            except UnicodeDecodeError:
                continue
        raise PipelineError("Could not decode the text file — please re-save it as UTF-8.")
    except OSError as exc:
        raise PipelineError(f"Could not read the text file ({path!r}): {exc}")


def extract_spoken_text(original: str) -> Tuple[str, Optional[int], Optional[int]]:
    """Remove every § (never spoken) and report the first one.

    Returns (spoken_text, marker_index_in_original, marker_index_in_spoken).
    Each § is replaced by a plain space so neighbouring words are never glued
    together; the replacement is length-preserving, so character positions
    before the marker stay aligned with the spoken text.
    """
    marker_idx = original.find(SECTION_MARKER)
    if marker_idx < 0:
        return original.strip(), None, None
    replaced = original.replace(SECTION_MARKER, " ")
    leading = len(replaced) - len(replaced.lstrip())
    spoken = replaced[leading:].rstrip()
    return spoken, marker_idx, max(0, marker_idx - leading)


# ─────────────────────────────── TTS (edge-tts) ───────────────────────────────

_ALLCAPS_WORD_RE = re.compile(r"\b[A-Z]+(?:'[A-Z]+)*\b")


def normalize_caps_for_tts(text: str) -> str:
    """Title-case any ALL-CAPS word before it reaches edge-tts.

    This is purely a synthesis-time transform: it only affects what gets
    *spoken*. The original text (with your caps intact) is still what gets
    matched up and displayed in captions, so "MOM" still shows as "MOM" on
    screen — it just no longer gets pronounced as "M O M".
    """
    def repl(match: "re.Match[str]") -> str:
        word = match.group(0)
        if len(word) < 2 or word.upper() in TTS_ACRONYM_WHITELIST:
            return word                              # leave real acronyms spelled
        return word.capitalize()                     # "MOM" -> "Mom", "DON'T" -> "Don't"

    return _ALLCAPS_WORD_RE.sub(repl, text)


def _new_submaker():
    try:
        return edge_tts.SubMaker()
    except Exception:
        return None


def _feed_submaker(sub_maker, chunk: Dict[str, Any]) -> None:
    """Feed a WordBoundary chunk, tolerating old and new SubMaker APIs."""
    if sub_maker is None:
        return
    try:
        sub_maker.feed(chunk)                      # edge-tts >= 6.1.9 (message dict)
        return
    except TypeError:
        pass
    except Exception:
        return
    try:                                           # legacy: feed(text, offset, duration)
        sub_maker.feed(chunk.get("text", ""), chunk.get("offset", 0),
                       chunk.get("duration", 0))
    except Exception:
        pass


def _submaker_srt(sub_maker) -> Optional[str]:
    if sub_maker is None:
        return None
    for attr in ("create", "get_srt"):
        fn = getattr(sub_maker, attr, None)
        if callable(fn):
            try:
                value = fn()
            except Exception:
                continue
            if isinstance(value, str) and value.strip():
                return value
    return None


async def _synthesize(text: str, voice: str,
                      audio_path: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    communicate = edge_tts.Communicate(text, voice, boundary="WordBoundary")
    if not hasattr(communicate, "stream"):
        raise PipelineError("Your edge-tts version does not support streaming; "
                            "upgrade it with 'pip install -U edge-tts'.")
    audio = bytearray()
    boundaries: List[Dict[str, Any]] = []
    sub_maker = _new_submaker()
    async for chunk in communicate.stream():
        kind = chunk.get("type")
        if kind == "audio":
            audio.extend(chunk.get("data") or b"")
        elif kind == "WordBoundary":
            boundaries.append({
                "text": str(chunk.get("text", "") or ""),
                "offset": int(chunk.get("offset", 0)),
                "duration": int(chunk.get("duration", 0)),
            })
            _feed_submaker(sub_maker, chunk)       # SubMaker consumes the same events
    if not audio:
        raise PipelineError("edge-tts produced no audio. The text may be empty or "
                            "the speech service unreachable — check your network.")
    Path(audio_path).write_bytes(bytes(audio))
    return boundaries, _submaker_srt(sub_maker)


def generate_tts(text: str, voice: str,
                 audio_path: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    log.info("Synthesizing %d characters with voice %s ...", len(text), voice)
    try:
        return asyncio.run(_synthesize(text, voice, audio_path))
    except PipelineError:
        raise
    except Exception as exc:                       # network / auth / library failures
        raise PipelineError(
            f"TTS synthesis failed: {exc}. Verify network access and your "
            "edge-tts installation (pip install -U edge-tts)."
        ) from exc


# ──────────────────── narration decode & word-level alignment ────────────────


def decode_audio_to_wav(src_path: str, dst_path: str) -> None:
    """Decode the TTS MP3 to flat PCM exactly as ffmpeg decodes it in the
    final composite. From here on EVERYTHING (duration probe, Whisper
    alignment, caption windows, the mux itself) reads this one file, so
    every timing decision lives on the timeline the viewer actually hears
    — the classic MP3 decoder-priming drift cannot occur."""
    cmd = [FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",  # type: ignore[list-item]
           "-nostdin", "-i", src_path, "-vn",
           "-ar", str(NARRATION_SAMPLE_RATE), "-ac", str(NARRATION_CHANNELS),
           "-c:a", "pcm_s16le", dst_path]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=600)
    except subprocess.TimeoutExpired as exc:
        raise PipelineError("Timed out while decoding the narration audio.") from exc
    except OSError as exc:
        raise PipelineError(f"Could not run ffmpeg to decode the narration: {exc}") from exc
    if proc.returncode != 0 or not os.path.isfile(dst_path):
        lines = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = lines[-1] if lines else "unknown ffmpeg error"
        raise PipelineError(f"Could not decode the narration audio: {detail}")
    log.info("Narration decoded to PCM %d Hz / %d ch — one shared timeline.",
             NARRATION_SAMPLE_RATE, NARRATION_CHANNELS)


def _seconds_to_boundaries(timed: List[Tuple[str, float, float]]) -> List[Dict[str, Any]]:
    """(text, start, end) in seconds → boundary events in edge-tts's shape
    (offset/duration in 100 ns ticks), so the rest of the pipeline is
    alignment-source agnostic."""
    bounds: List[Dict[str, Any]] = []
    for token, start, end in timed:
        token = str(token).strip()
        if not token or not token.strip(_PUNCT_CHARS):
            continue                                # punctuation-only tokens
        start = max(0.0, float(start))
        end = max(start, float(end))
        bounds.append({
            "text": token,
            "offset": int(round(start * 10_000_000.0)),
            "duration": int(round((end - start) * 10_000_000.0)),
        })
    bounds.sort(key=lambda b: b["offset"])
    return bounds


def whisper_word_boundaries(audio_path: str) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    """Re-transcribe the narration locally with Whisper (word_timestamps=True)
    so every caption window is measured on the audio that actually ships.

    Backends are tried in order — stable-ts, faster-whisper, openai-whisper —
    matching their word-timing quality. All are OPTIONAL installs; when none
    is importable (or every one fails) this returns (None, "") and the caller
    falls back to the TTS word boundaries.

    Returns (boundaries, backend_description).
    """
    model_name = (os.environ.get("WHISPER_MODEL") or WHISPER_MODEL_NAME).strip()
    log.info("Whisper alignment: loading model %r (first use may download it; "
             "CPU transcription of long narrations takes a few minutes) ...",
             model_name)

    # 1 ── stable-ts: purpose-built word-level timing on top of Whisper
    try:
        import stable_whisper  # type: ignore
    except Exception:
        stable_whisper = None  # type: ignore[assignment]
    if stable_whisper is not None:
        try:
            model = stable_whisper.load_model(model_name)
            result = model.transcribe(audio_path, language=WHISPER_LANGUAGE)
            segments = getattr(result, "word_segments", None) or []
            timed = [(str(getattr(w, "word", "") or ""),
                      float(getattr(w, "start", 0.0)),
                      float(getattr(w, "end", 0.0))) for w in segments]
            return _seconds_to_boundaries(timed), f"stable-ts ({model_name})"
        except Exception as exc:
            log.warning("stable-ts alignment failed (%s); trying other backends.", exc)

    # 2 ── faster-whisper: fast, low-memory, excellent word timestamps
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except Exception:
        WhisperModel = None  # type: ignore[assignment]
    if WhisperModel is not None:
        try:
            model = WhisperModel(model_name)
            segments, _info = model.transcribe(audio_path, word_timestamps=True,
                                               language=WHISPER_LANGUAGE)
            timed = []
            for segment in segments:
                for word in segment.words or []:
                    timed.append((str(word.word or ""), float(word.start),
                                  float(word.end)))
            return _seconds_to_boundaries(timed), f"faster-whisper ({model_name})"
        except Exception as exc:
            log.warning("faster-whisper alignment failed (%s); trying other backends.", exc)

    # 3 ── openai-whisper: the reference implementation
    try:
        import whisper  # type: ignore
    except Exception:
        whisper = None  # type: ignore[assignment]
    if whisper is not None:
        try:
            model = whisper.load_model(model_name)
            result = model.transcribe(audio_path, word_timestamps=True,
                                      language=WHISPER_LANGUAGE)
            timed = []
            for segment in result.get("segments", []):
                for word in segment.get("words", []):
                    timed.append((str(word.get("word", "") or ""),
                                  float(word.get("start", 0.0)),
                                  float(word.get("end", 0.0))))
            return _seconds_to_boundaries(timed), f"whisper ({model_name})"
        except Exception as exc:
            log.warning("openai-whisper alignment failed (%s).", exc)

    return None, ""


def _leading_silence_end(wav_path: str) -> Optional[float]:
    """Time at which speech actually begins in the WAV (the end of the
    leading silence), measured with ffmpeg's silencedetect. None when there
    is no measurable leading silence or the probe fails."""
    cmd = [FFMPEG_BIN, "-hide_banner", "-nostdin", "-i", wav_path,  # type: ignore[list-item]
           "-af", f"silencedetect=noise={SILENCE_NOISE_FLOOR}:d={SILENCE_MIN_DURATION}",
           "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=180)
    except (OSError, subprocess.SubprocessError):
        return None
    pending_start: Optional[float] = None
    for match in re.finditer(r"silence_(start|end):\s*(-?\d+(?:\.\d+)?)",
                             proc.stderr.decode("utf-8", "replace")):
        kind, value = match.group(1), float(match.group(2))
        if kind == "start":
            pending_start = max(0.0, value)
        elif pending_start is not None and pending_start <= 0.05:
            return max(0.0, value)                  # first speech onset
    return None


def _calibrate_boundaries_to_audio(boundaries: List[Dict[str, Any]],
                                   wav_path: str) -> List[Dict[str, Any]]:
    """Shift TTS word boundaries onto the decoded audio's timeline.

    edge-tts offsets are nominally relative to the synthesized stream; the
    MP3 decoder's priming samples can push the real speech a few dozen
    milliseconds later inside the WAV that actually gets muxed. We measure
    where speech starts in the WAV and apply that offset to every boundary
    (bounded, and only when it is big enough to matter)."""
    if not boundaries:
        return boundaries
    speech_start = _leading_silence_end(wav_path)
    if speech_start is None:
        return boundaries
    first_word = min(b["offset"] for b in boundaries) / 10_000_000.0
    delta = speech_start - first_word
    if (abs(delta) < SILENCE_CALIBRATION_MIN_SHIFT
            or abs(delta) > SILENCE_CALIBRATION_MAX_SHIFT):
        return boundaries
    log.info("Calibrating TTS word timings by %+.0f ms (speech measured at %.3f s).",
             delta * 1000.0, speech_start)
    for boundary in boundaries:
        shifted = boundary["offset"] / 10_000_000.0 + delta
        boundary["offset"] = int(round(shifted * 10_000_000.0))
    return boundaries


# ─────────────────────── word timings, § mapping, captions ────────────────────

_PUNCT_CHARS = string.punctuation + "“”‘’«»…–—"


def _find_token(text: str, token: str, cursor: int) -> Optional[Tuple[int, int]]:
    idx = text.find(token, cursor)
    if idx >= 0:
        return idx, idx + len(token)
    core = token.strip(_PUNCT_CHARS)               # TTS may keep/strip punctuation
    if core and core != token:
        idx = text.find(core, cursor)
        if idx >= 0:
            return idx, idx + len(core)
    lowered = text.lower()
    if len(lowered) == len(text):                  # case folding kept indices valid
        idx = lowered.find(token.lower(), cursor)
        if idx >= 0:
            return idx, idx + len(token)
    return None


def map_word_timings(spoken: str,
                     raw_boundaries: List[Dict[str, Any]]) -> List[WordTiming]:
    """Attach character positions (inside `spoken`) to each spoken word.

    The word TEXT stored for each timing is the actual substring sliced out
    of `spoken` at the matched position — never the token as reported by the
    TTS/Whisper backend. Both edge-tts's own normalizer and Whisper's fresh
    re-transcription can silently change a word's case (that's why captions
    were coming back lowercase even when the script had "MOM" in caps), but
    `_find_token` already matches case-insensitively, so the original casing
    from the script is recovered here regardless of what the engine reported.
    """
    words: List[WordTiming] = []
    cursor = 0
    unmatched = 0
    for event in raw_boundaries:
        token = str(event.get("text", "")).strip()
        if not token or not token.strip(_PUNCT_CHARS):
            continue                                # punctuation-only events
        start = event.get("offset", 0) / 10_000_000.0          # 100 ns ticks
        end = start + event.get("duration", 0) / 10_000_000.0
        found = _find_token(spoken, token, cursor)
        if found is None:
            unmatched += 1
            words.append(WordTiming(token, start, end, None))
        else:
            begin, stop = found
            words.append(WordTiming(spoken[begin:stop], start, end, begin))
            cursor = stop
    if unmatched:
        log.warning("%d word timing(s) could not be located in the script text; "
                    "their captions still play by time.", unmatched)
    words.sort(key=lambda w: w.start)
    return words


def compute_overlay_end(words: List[WordTiming],
                        marker_spoken_idx: Optional[int],
                        t_audio: float) -> float:
    """T_overlay: start of the first word at/after the § position.

    `words` is sorted by playback start time (see map_word_timings), which
    is NOT the same thing as text order. edge-tts boundaries always keep
    the two in lockstep, but Whisper backends occasionally hand back a
    word with a bogus near-zero timestamp (a hallucinated/mistimed token)
    even though its matched char_index correctly points to somewhere late
    in the script. Scanning in start-time order would then find that
    mistimed-but-textually-late word first and report T_overlay ~ 0,
    making the overlay vanish instantly instead of showing until the
    marker. To stay correct under that failure mode we pick the candidate
    by its TEXT position (lowest char_index at/after the marker) rather
    than by whichever one happens to appear earliest in the time-sorted
    list, and only then read off its start time.
    """
    if marker_spoken_idx is None:
        return t_audio
    candidates = [w for w in words
                 if w.char_index is not None and w.char_index >= marker_spoken_idx]
    if not candidates:
        log.info("Marker sits after the last spoken word — the overlay stays for "
                 "the whole narration.")
        return t_audio
    target = min(candidates, key=lambda w: w.char_index)
    log.info("Marker maps to the start of %r at t=%.3f s.", target.text, target.start)
    return min(max(0.0, target.start), t_audio)


def select_caption_words(words: List[WordTiming], t_overlay: float) -> List[WordTiming]:
    """Only words spoken at/after T_overlay get captions, so the first caption
    appears the moment the overlay image disappears (never while it is shown)."""
    return [w for w in words if w.start >= t_overlay - CAPTION_START_TOLERANCE]


def _ends_sentence(token: str) -> bool:
    """True when a word carries sentence-final punctuation (Whisper keeps it
    attached to the token; edge-tts tokens simply never match, which is
    fine — the pause and size rules still break groups there)."""
    stripped = token.rstrip("\"'”’)]}")
    return bool(stripped) and stripped[-1] in CAPTION_BREAK_PUNCTUATION


def build_caption_cards(words: List[WordTiming], t_audio: float,
                        t_overlay: float = 0.0) -> List[CaptionCard]:
    """Group timed words into dynamic 1-3 word cards (Reddit/TikTok style)
    with frame-accurate, overlap-free windows.

    Grouping — first match wins:
      * sentence-final punctuation closes the card after that word;
      * a spoken pause > CAPTION_BREAK_GAP_SECONDS closes the card;
      * CAPTION_MAX_WORDS and CAPTION_MAX_CHARS are hard ceilings.

    Timing — applied in this order:
      1. a card starts when its first word is spoken (never before
         T_overlay) and runs to its last word's end;
      2. the readability floor may stretch a card's END into the following
         silence — never past the next card's first word. (The old code
         absorbed the FOLLOWING words into a short card, which made
         captions appear before those words were spoken: a structural
         desync. Ends now only ever stretch into silence.)
      3. every window is snapped onto the TARGET_FPS frame grid — starts
         round DOWN, ends round UP — so each frame on which a word is
         audible shows its caption, and switches land exactly on frame
         boundaries (the filter graph runs the background through
         fps=TARGET_FPS before any `enable` window is evaluated);
      4. a final overlap guard pulls any end that would touch the next
         card's start back by one full frame: ffmpeg's between() is
         inclusive on both ends, so equality would double-display two
         cards for one frame.
    """
    usable = [w for w in words if 0.0 <= w.start < t_audio]

    # ── 1. group words into cards ─────────────────────────────────────────
    cards: List[CaptionCard] = []
    i = 0
    while i < len(usable):
        group = [usable[i]]
        i += 1
        while i < len(usable) and len(group) < CAPTION_MAX_WORDS:
            nxt = usable[i]
            candidate = " ".join(w.text for w in group) + " " + nxt.text
            gap = nxt.start - group[-1].end
            if (gap > CAPTION_BREAK_GAP_SECONDS
                    or _ends_sentence(group[-1].text)
                    or len(candidate) > CAPTION_MAX_CHARS):
                break
            group.append(nxt)
            i += 1
        start = max(group[0].start, t_overlay)
        end = max(group[-1].end, start + 0.02)        # whisper jitter safety
        cards.append(CaptionCard(" ".join(w.text for w in group), start, end))
    if not cards:
        return cards

    # ── 2. single delay before the next card (no floor, no linger) ────────
    # NEXT_CARD_DELAY_SECONDS is in final-video seconds; these times are
    # PRE-speed, so it is scaled by SPEED_FACTOR. The last card ends with
    # its final word.
    delay = NEXT_CARD_DELAY_SECONDS * SPEED_FACTOR
    for idx, card in enumerate(cards):
        if idx + 1 < len(cards):
            card.end = max(cards[idx + 1].start - delay, card.start + 0.001)
        else:
            card.end = min(max(card.end, card.start + 0.001), t_audio)

    # ── 3. snap every window onto the frame grid (starts down, ends up) ──
    fps = float(TARGET_FPS)
    for card in cards:
        s_idx = int(math.floor(card.start * fps + 1e-6))
        e_idx = int(math.ceil(card.end * fps - 1e-6))
        if e_idx <= s_idx:
            e_idx = s_idx + 1                          # at least one frame
        start_q = s_idx / fps
        if t_overlay > 0.0:
            start_q = max(start_q, t_overlay)          # never under the overlay
        card.start = start_q
        card.end = max(min(e_idx / fps, t_audio), start_q + 1.0 / fps)

    # ── 4. final overlap guard (between() is inclusive on both ends) ──────
    frame = 1.0 / TARGET_FPS
    for idx in range(len(cards) - 1):
        limit = cards[idx + 1].start - frame
        if limit > cards[idx].start:
            cards[idx].end = min(cards[idx].end, limit)
    return cards


def _srt_stamp(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _words_to_srt(words: List[WordTiming]) -> str:
    """Word-level SRT (debug artefact / external editing)."""
    blocks = [f"{i}\n{_srt_stamp(w.start)} --> {_srt_stamp(max(w.end, w.start))}\n{w.text}\n"
              for i, w in enumerate(words, 1)]
    return "\n".join(blocks)


def _cards_to_srt(cards: List[CaptionCard]) -> str:
    """SRT of the caption cards exactly as they appear on screen."""
    blocks = [f"{i}\n{_srt_stamp(c.start)} --> {_srt_stamp(max(c.end, c.start))}\n{c.text}\n"
              for i, c in enumerate(cards, 1)]
    return "\n".join(blocks)


# ─────────────────────────────── image preparation ────────────────────────────

_FONT_CANDIDATES = [
    # Windows — heavy display faces first (the Reddit/TikTok caption look)
    r"C:\Windows\Fonts\arialblk.ttf",              # Arial Black
    r"C:\Windows\Fonts\impact.ttf",                # Impact
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Helvetica.ttc",
    "/Library/Fonts/Arial Black.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
]


def _font_glob_candidates() -> List[str]:
    """User-installed display fonts (Montserrat ExtraBold & friends) that are
    not part of the OS's standard set — checked before the system fallbacks,
    so dropping a font into the user font folder is enough to use it."""
    roots: List[str] = []
    home = os.path.expanduser("~")
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        roots.append(os.path.join(local, "Microsoft", "Windows", "Fonts"))
    roots += [os.path.join(home, ".fonts"),
              os.path.join(home, ".local", "share", "fonts"),
              "/Library/Fonts",
              "/usr/share/fonts",
              "/usr/local/share/fonts"]
    stems = ("*ontserrat*xtra*", "*ontserrat*old*", "*mpact*", "*rial*lack*")
    patterns = [stem + ext for stem in stems for ext in (".ttf", ".otf")]
    hits: List[str] = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for pattern in patterns:
            hits.extend(sorted(glob.glob(os.path.join(root, pattern))))
    return hits


def find_font() -> str:
    override = os.environ.get(FONT_ENV_VAR)
    if override:
        if os.path.isfile(override):
            return override
        log.warning("%s=%r does not exist — ignoring.", FONT_ENV_VAR, override)
    # Heavy display faces first: Arial Black → Impact → any ExtraBold
    # Montserrat the user installed → the system's regular bold faces.
    for candidate in _font_glob_candidates() + _FONT_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    try:                                            # fontconfig (Linux/macOS)
        for pattern in ("Arial Black", "Impact", "sans:style=Bold",
                        "sans:bold", "DejaVu Sans:bold"):
            out = subprocess.run(["fc-match", "-f", "%{file}", pattern],
                                 capture_output=True, text=True, timeout=15)
            path = (out.stdout or "").strip()
            if out.returncode == 0 and path and os.path.isfile(path):
                return path
    except (OSError, subprocess.SubprocessError):
        pass
    raise PipelineError(
        "No usable bold font was found for the captions. Install one (Arial "
        "Black, Impact, Montserrat ExtraBold, DejaVu Sans…) or set the "
        "CAPTION_FONT environment variable to the path of a .ttf file."
    )


def _require_readable_image(path: str, label: str) -> None:
    try:
        with Image.open(path) as im:
            im.load()
    except Exception as exc:
        raise PipelineError(f"The {label} could not be opened ({path!r}): {exc}")


def prepare_overlay_image(src: str, canvas_w: int, canvas_h: int, out_png: str) -> str:
    """Scale the main overlay to ~65% of the canvas AREA (aspect preserved,
    clamped so it never overflows the canvas)."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        target_area = OVERLAY_AREA_RATIO * canvas_w * canvas_h
        area_scale = math.sqrt(target_area / float(im.width * im.height))
        fit_scale = min(canvas_w / im.width, canvas_h / im.height)
        scale = min(area_scale, fit_scale)
        new_size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
        im = im.resize(new_size, _RESAMPLE)
        im.save(out_png, "PNG")
    coverage = 100.0 * new_size[0] * new_size[1] / (canvas_w * canvas_h)
    log.info("Overlay image: %dx%d (%.0f%% of the canvas area).",
             new_size[0], new_size[1], coverage)
    return out_png


def prepare_logo_image(src: str, out_png: str) -> str:
    """Logo canvas is strictly 135x80 (content letter-boxed, alpha-padded)."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        scale = min(LOGO_SIZE[0] / im.width, LOGO_SIZE[1] / im.height)
        inner = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
        im = im.resize(inner, _RESAMPLE)
        canvas = Image.new("RGBA", LOGO_SIZE, (0, 0, 0, 0))
        canvas.paste(im, ((LOGO_SIZE[0] - inner[0]) // 2,
                          (LOGO_SIZE[1] - inner[1]) // 2), im)
        canvas.save(out_png, "PNG")
    log.info("Logo image: strict %dx%d canvas, lower-right corner.",
             LOGO_SIZE[0], LOGO_SIZE[1])
    return out_png


def render_caption_card(text: str, font_path: str,
                        base_size: int, max_width: int) -> "Image.Image":
    """Heavy white text with a thick black outline on a transparent card —
    high-contrast Reddit/TikTok caption style that stays legible over any
    background footage. A fixed line height keeps the vertical position
    stable from card to card (no visible bounce between words)."""
    text = text.upper() if CAPTION_UPPERCASE else text
    size = base_size
    while True:
        font = ImageFont.truetype(font_path, size)
        stroke = max(CAPTION_MIN_STROKE, int(round(size * CAPTION_STROKE_RATIO)))
        padding = stroke + max(6, size // 9)
        scratch = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        left, top, right, bottom = scratch.textbbox(
            (0, 0), text, font=font, stroke_width=stroke)
        text_w, text_h = right - left, bottom - top
        if text_w + 2 * padding <= max_width or size <= MIN_CAPTION_FONT_SIZE:
            break
        size = max(MIN_CAPTION_FONT_SIZE, int(size * 0.88))   # shrink long cards
    line_height = int(size * 1.6)
    image = Image.new("RGBA", (max(1, text_w + 2 * padding), line_height),
                      (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.text((padding - left, (line_height - text_h) // 2 - top), text,
              font=font, fill=CAPTION_FILL,
              stroke_width=stroke, stroke_fill=CAPTION_STROKE)
    return image


def render_caption_cards(cards: List[CaptionCard], font_path: str,
                         canvas_w: int, canvas_h: int, temp_dir: str) -> List[str]:
    """Render every non-empty card and pack them into a handful of PNG
    "atlas" sheets (simple shelf packing) instead of one file per card.

    Hundreds or thousands of caption cards as separate ffmpeg inputs either
    blow the Windows command-line length limit (one -i per card), or, if
    loaded through the `movie` filter instead, hit the number of files
    ffmpeg has to open at once while configuring the filter graph — which
    can exceed the OS's open-file-handle limit and fail with an opaque
    "Invalid argument". Packing the cards into a few atlas sheets means
    ffmpeg only ever opens a handful of image inputs; each card is then
    pulled out of its sheet with a cheap `crop` filter before being
    overlaid (see build_filter_graph).

    Sets atlas_index/atlas_x/atlas_y/atlas_w/atlas_h on every non-empty
    card (atlas_index stays None for a card with no text) and returns the
    list of atlas PNG paths, in the order atlas_index refers to them.
    """
    base_size = max(MIN_CAPTION_FONT_SIZE,
                    min(int(round(canvas_h * CAPTION_FONT_HEIGHT_RATIO)),
                        int(round(canvas_w * CAPTION_FONT_WIDTH_RATIO))))
    max_width = int(canvas_w * 0.92)
    atlas_w = max_width + 16           # guarantee any single card fits width-wise
    log.info("Rendering %d caption card(s) at ~%d px (outline ≥ %d px) ...",
             len(cards), base_size, CAPTION_MIN_STROKE)

    atlas_paths: List[str] = []
    atlas_img: Optional[Image.Image] = None
    cursor_x = cursor_y = row_h = 0

    def _flush_atlas(used_h: int) -> None:
        nonlocal atlas_img
        if atlas_img is None:
            return
        cropped = atlas_img.crop((0, 0, atlas_w, max(1, used_h)))
        path = os.path.join(temp_dir, f"atlas_{len(atlas_paths):03d}.png")
        try:
            cropped.save(path, "PNG")
        finally:
            cropped.close()
        atlas_img.close()
        atlas_img = None
        atlas_paths.append(path)

    for i, card in enumerate(cards):
        if not card.text.strip():
            continue
        image = render_caption_card(card.text, font_path, base_size, max_width)
        w, h = image.size
        if atlas_img is None:
            atlas_img = Image.new("RGBA", (atlas_w, ATLAS_MAX_H), (0, 0, 0, 0))
            cursor_x = cursor_y = row_h = 0
        if cursor_x + w > atlas_w:                 # wrap to the next row
            cursor_x = 0
            cursor_y += row_h
            row_h = 0
        if cursor_y + h > ATLAS_MAX_H:              # this sheet is full
            _flush_atlas(cursor_y)
            atlas_img = Image.new("RGBA", (atlas_w, ATLAS_MAX_H), (0, 0, 0, 0))
            cursor_x = cursor_y = row_h = 0
        atlas_img.paste(image, (cursor_x, cursor_y), image)
        image.close()
        card.atlas_index = len(atlas_paths)
        card.atlas_x, card.atlas_y = cursor_x, cursor_y
        card.atlas_w, card.atlas_h = w, h
        cursor_x += w
        row_h = max(row_h, h)
        if (i + 1) % 100 == 0:
            log.info("  … %d/%d cards rendered", i + 1, len(cards))

    _flush_atlas(cursor_y + row_h)
    log.info("Packed %d caption card(s) into %d atlas sheet(s).",
             sum(1 for c in cards if c.atlas_index is not None), len(atlas_paths))
    return atlas_paths


# ─────────────────────────────── ffmpeg layer ─────────────────────────────────


def atempo_chain(speed: float) -> str:
    """ffmpeg's atempo only accepts 0.5-2.0 per instance; chain for anything else."""
    parts: List[str] = []
    remaining = speed
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining *= 2.0
    parts.append(f"atempo={remaining:.6f}")
    return ",".join(parts)


def _fmt_window_start(t: float) -> str:
    """Format an enable-window START for the filter graph: floored to the
    microsecond. Flooring can only open the window ≤1 µs early — never a
    whole frame — so the first frame of a spoken word is always covered."""
    return f"{math.floor(t * 1_000_000 + 1e-9) / 1_000_000:.6f}"


def _fmt_window_end(t: float) -> str:
    """Format an enable-window END for the filter graph: ceiled to the
    microsecond. Plain %.6f truncation of a grid time like 28/30 would drop
    the window's final frame; ceiling adds ≤1 µs — far below one frame."""
    return f"{math.ceil(t * 1_000_000 - 1e-9) / 1_000_000:.6f}"


def build_filter_graph(cards: List[CaptionCard], t_audio: float, t_overlay: float,
                       mix_bg_audio: bool, bg_has_audio: bool) -> Tuple[str, str]:
    """Build the composite filter graph.

    Input indices (must match build_main_command):
        0 = background video (+ its audio, in mix mode), 1 = narration audio,
        2 = scaled overlay image, 3 = logo, 4.. = caption-card atlas sheets
        (as many as render_caption_cards produced, in atlas_index order).

    Caption cards are never passed as one ffmpeg -i per card — with
    hundreds/thousands of cards that either blows the Windows
    command-line length limit, or (via the `movie` filter) the number of
    files ffmpeg opens at once while configuring the graph. Instead each
    card is packed into one of a few atlas sheets (render_caption_cards),
    and here it's pulled out with a cheap `crop` filter on that sheet's
    input before being overlaid — the input count stays small and
    constant no matter how many cards there are.

    Frame-accurate sync strategy, in graph order:
      * the background is normalised to constant TARGET_FPS at the very
        head, so every `enable` window below is evaluated on a known,
        uniform frame grid — the pre-speed timeline the caption windows
        were snapped onto in build_caption_cards;
      * the speed-up is the LAST video step, after all windows have been
        evaluated, so every timestamp above stays in original time;
      * the output frame rate is re-locked to TARGET_FPS after setpts, so
        the delivered file is hard CFR (no VFR jitter on any player).

    Returns (graph_text, audio_map) where audio_map is an ffmpeg -map value.
    """
    statements: List[str] = []

    statements.append(f"[0:v]fps={TARGET_FPS}[v_base]")
    current = "[v_base]"

    if t_overlay > 0.0:                              # main overlay: dead centre
        # lt() (not between()) so the overlay is already gone on the exact
        # frame where the first caption appears.
        statements.append(
            f"{current}[2:v]overlay="
            "x=(main_w-overlay_w)/2:y=(main_h-overlay_h)/2:"
            f"enable='lt(t,{_fmt_window_start(t_overlay)})'[v_ovl]"
        )
        current = "[v_ovl]"

    statements.append(                               # logo: lower-right, shifted left
        f"{current}[3:v]overlay=x=main_w-overlay_w-{LOGO_MARGIN_RIGHT}:"
        f"y=main_h-overlay_h[v_logo]"
    )
    current = "[v_logo]"

    for i, card in enumerate(cards):                 # caption cards, centred
        if card.atlas_index is None:
            continue
        crop_label = f"c_cap{i}"
        label = f"v_cap{i}"
        atlas_input = ATLAS_INPUT_BASE + card.atlas_index
        statements.append(
            f"[{atlas_input}:v]crop={card.atlas_w}:{card.atlas_h}:"
            f"{card.atlas_x}:{card.atlas_y}[{crop_label}]"
        )
        statements.append(
            f"{current}[{crop_label}]overlay="
            "x=(main_w-overlay_w)/2:y=(main_h-overlay_h)/2:"
            f"enable='between(t,{_fmt_window_start(card.start)},"
            f"{_fmt_window_end(card.end)})'[{label}]"
        )
        current = f"[{label}]"

    if SPEED_FACTOR != 1.0:
        statements.append(
            f"{current}setpts=PTS/{SPEED_FACTOR:.6f},"
            f"fps={TARGET_FPS},format=yuv420p[vout]")
    else:
        statements.append(f"{current}fps={TARGET_FPS},format=yuv420p[vout]")

    speed_audio = atempo_chain(SPEED_FACTOR) if SPEED_FACTOR != 1.0 else None
    audio_map = "1:a"                                # default: narration only
    if mix_bg_audio and bg_has_audio:
        statements.append(
            f"[0:a]atrim=duration={t_audio:.3f},asetpts=PTS-STARTPTS,"
            f"volume={BG_AUDIO_VOLUME},aresample=44100[a_bg]"
        )
        statements.append("[1:a]aresample=44100[a_nar]")
        if speed_audio:
            statements.append("[a_bg][a_nar]amix=inputs=2:duration=first:normalize=0[a_mix]")
            statements.append(f"[a_mix]{speed_audio}[aout]")
        else:
            statements.append("[a_bg][a_nar]amix=inputs=2:duration=first:normalize=0[aout]")
        audio_map = "[aout]"
    elif speed_audio:
        statements.append(f"[1:a]{speed_audio}[aout]")
        audio_map = "[aout]"
    return ";\n".join(statements), audio_map


def build_main_command(cfg: RunConfig, narration_path: str, overlay_png: str,
                       logo_png: str, atlas_paths: List[str], graph_path: str,
                       t_audio: float, loop_bg: bool, audio_map: str) -> List[str]:
    args: List[str] = []
    if loop_bg:
        args += ["-stream_loop", "-1"]               # background shorter than audio
    args += ["-i", cfg.bg_path, "-i", narration_path,
             "-i", overlay_png, "-i", logo_png]
    # Atlas sheets start at input index ATLAS_INPUT_BASE (must match
    # build_filter_graph). There are only a handful of these regardless of
    # how many caption cards there are — see render_caption_cards.
    for atlas_path in atlas_paths:
        args += ["-i", atlas_path]
    args += [
        "-filter_complex_script", graph_path,
        "-map", "[vout]",
        "-map", audio_map,
        *VIDEO_CODEC_ARGS,
        *AUDIO_CODEC_ARGS,
        "-movflags", "+faststart",
        "-t", f"{t_audio / SPEED_FACTOR:.3f}",      # output == narration length / speed
    ]
    return args


def run_ffmpeg(cmd: List[str], total_seconds: float, label: str) -> None:
    """Run ffmpeg with live progress logging and a readable error on failure."""
    if FFMPEG_BIN is None:
        raise PipelineError("ffmpeg binary is not available.")
    preview = " ".join(cmd)
    if len(preview) > 1600:
        preview = preview[:1600] + f" … ({len(cmd)} arguments total)"
    log.debug("ffmpeg command: %s", preview)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL)
    stdout, stderr = proc.stdout, proc.stderr
    assert stdout is not None and stderr is not None

    stderr_tail: List[bytes] = []

    def _drain_stderr() -> None:
        for line in iter(stderr.readline, b""):      # type: ignore[union-attr]
            stderr_tail.append(line)
            del stderr_tail[:-200]                   # keep the last 200 lines

    watcher = threading.Thread(target=_drain_stderr, daemon=True)
    watcher.start()

    interval = max(2.0, min(15.0, total_seconds / 20.0)) if total_seconds > 0 else 5.0
    last_reported = -interval
    for raw in iter(stdout.readline, b""):           # type: ignore[union-attr]
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith(("out_time_ms=", "out_time_us=")):
            continue
        try:
            # Quirk: ffmpeg reports microseconds in both out_time_ms and out_time_us.
            seconds = int(line.split("=", 1)[1]) / 1_000_000.0
        except ValueError:
            continue
        if seconds - last_reported >= interval:
            pct = (100.0 * seconds / total_seconds) if total_seconds > 0 else 0.0
            log.info("%-14s %7.1f s / %.1f s  (%3.0f%%)", label, seconds,
                     total_seconds, pct)
            last_reported = seconds
    stdout.close()
    return_code = proc.wait()
    watcher.join(timeout=5)
    stderr.close()                                   # release the pipe fully
    if return_code != 0:
        detail = b"".join(stderr_tail).decode("utf-8", "replace").strip()
        raise PipelineError(
            f"ffmpeg failed while '{label}' (exit code {return_code}):\n"
            f"{detail or '(no stderr output)'}"
        )


def encode_video(core_args: List[str], total_seconds: float, label: str,
                 final_path: str) -> None:
    """Encode to <name>.part.mp4 first, then atomically rename on success."""
    base, ext = os.path.splitext(final_path)
    part_path = base + ".part" + (ext or ".mp4")
    cmd = [FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",  # type: ignore[list-item]
           "-nostdin", "-progress", "pipe:1"] + core_args + [part_path]
    try:
        run_ffmpeg(cmd, total_seconds, label)
    except BaseException:
        _safe_unlink(part_path)                      # never leave half-written files
        raise
    os.replace(part_path, final_path)
    log.info("Wrote %s (%s).", final_path, _human_size(os.path.getsize(final_path)))


def export_tail(bg_path: str, start: float, bg: VideoInfo, final_path: str) -> None:
    """Export the remaining background footage (start -> end) as its own file,
    frame-rate locked to TARGET_FPS like the main render.

    This used to always re-encode at the same near-lossless settings as the
    delivered composite (-preset medium -crf 18), which made the tail step
    by far the slowest part of the run on a long background clip — even
    though the tail's picture is untouched raw footage, not anything that
    was actually composited.

    When the source is already at TARGET_FPS (the common case for stock
    background footage) no frame-rate conversion is needed at all, so we
    stream-copy instead of re-encoding: a near-instant remux rather than a
    multi-minute encode. Note this does mean the cut lands on the nearest
    preceding keyframe rather than the exact frame — fine for leftover
    footage, but mention it if frame-exact tail cuts ever matter to you.
    Only when the source's frame rate genuinely differs from TARGET_FPS do
    we fall back to encoding, and even then with a much faster preset
    (TAIL_VIDEO_CODEC_ARGS) than the main composite uses.
    """
    remaining = bg.duration - start
    core: List[str] = ["-ss", f"{start:.3f}", "-i", bg_path, "-map", "0:v:0"]
    if bg.has_audio:
        core += ["-map", "0:a:0"]
    if abs(bg.fps - TARGET_FPS) < 0.01:
        core += ["-c", "copy"]
    else:
        core += ["-vf", f"fps={TARGET_FPS}"]
        core += TAIL_VIDEO_CODEC_ARGS
        if bg.has_audio:
            core += AUDIO_CODEC_ARGS
    core += ["-movflags", "+faststart"]
    encode_video(core, remaining, "background replace", final_path)


# ─────────────────────────────── pipeline orchestration ───────────────────────


def capture_first_frame(video_path: str, out_dir: str) -> Optional[str]:
    """Show the first frame of `video_path` in ffplay, screenshot it with
    pyautogui and save it as CAPTURE.png in `out_dir`."""
    ffplay = shutil.which("ffplay")
    if not ffplay:
        log.warning("ffplay not found on PATH — CAPTURE screenshot skipped.")
        return None
    target = os.path.join(out_dir, CAPTURE_NAME + ".png")
    proc = None
    try:
        info = probe_video(video_path)
        # Window size: the video fitted inside the screen (margin keeps it clear
        # of the taskbar), aspect ratio preserved, even numbers.
        screen_w, screen_h = pyautogui.size()
        scale = min((screen_w - 40) / info.width, (screen_h - 120) / info.height, 1.0)
        win_w = max(2, int(info.width * scale) // 2 * 2)
        win_h = max(2, int(info.height * scale) // 2 * 2)
        # Borderless window pinned to the top-left corner, so the screenshot
        # region (0, 0, win_w, win_h) contains the video frame and nothing else.
        # select=eq(n,0) keeps only frame 0; ffplay stays open on it after EOF.
        proc = subprocess.Popen(
            [ffplay, "-an", "-loglevel", "quiet", "-window_title", CAPTURE_NAME,
             "-noborder", "-left", "0", "-top", "0",
             "-x", str(win_w), "-y", str(win_h),
             "-vf", "select=eq(n\\,0)", video_path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(CAPTURE_DELAY_SECONDS)
        pyautogui.screenshot(region=(0, 0, win_w, win_h)).save(target)
        log.info("First-frame screenshot saved: %s", target)
        return target
    except Exception as exc:                          # noqa: BLE001
        log.warning("CAPTURE screenshot failed: %s", exc)
        return None
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _print_summary(main_path: str, tail_path: Optional[str], t_audio: float,
                   t_overlay: float, voice: str, n_words: int, n_cards: int,
                   align_method: str, started: float) -> None:
    elapsed = format_elapsed(time.monotonic() - started)
    bar = "═" * 66
    log.info(bar)
    log.info("DONE — the video took %s to make.", elapsed)
    log.info("  Final video : %s", main_path)
    if tail_path:
        log.info("  Background  : %s (replaced by the unused footage)", tail_path)
    log.info("  Duration    : %.2f s (narration %.2f s, sped up x%.2f)",
             t_audio / SPEED_FACTOR, t_audio, SPEED_FACTOR)
    log.info("  Frame rate  : %d fps, hard CFR (caption grid: %d fps)",
             TARGET_FPS, TARGET_FPS)
    log.info("  Voice       : %s", voice)
    log.info("  Alignment   : %s", align_method)
    log.info("  Overlay     : visible 0 → %.2f s", t_overlay / SPEED_FACTOR)
    if n_cards:
        log.info("  Captions    : %d words on %d centred cards (1-%d words each), "
                 "from %.2f s on", n_words, n_cards, CAPTION_MAX_WORDS,
                 t_overlay / SPEED_FACTOR)
    else:
        log.info("  Captions    : none (no spoken words after the overlay ends)")
    log.info("  Total time  : %s", elapsed)
    log.info(bar)


def run_pipeline(cfg: RunConfig) -> None:
    started = time.monotonic()
    if not SPEED_FACTOR > 0:
        raise PipelineError("SPEED_FACTOR (top of the script) must be greater than 0.")
    if not isinstance(TARGET_FPS, int) or not 1 <= TARGET_FPS <= 240:
        raise PipelineError("TARGET_FPS (top of the script) must be an integer in [1, 240].")

    # 1 ── validate every provided path (spec: clear error + terminate) ──────
    for label, path in (("Text file", cfg.text_path), ("Background video", cfg.bg_path),
                        ("Overlay image", cfg.overlay_path), ("Logo image", cfg.logo_path)):
        if not os.path.isfile(path):
            raise PipelineError(f"{label} does not exist: {path}")
    if os.path.splitext(cfg.text_path)[1].lower() != ".txt":
        log.warning("Text file does not have a .txt extension — continuing anyway.")
    _require_readable_image(cfg.overlay_path, "overlay image")
    _require_readable_image(cfg.logo_path, "logo image")

    # 2 ── probe the background and enforce the chosen aspect ratio ──────────
    log.info("Probing background video: %s", cfg.bg_path)
    bg = probe_video(cfg.bg_path)
    log.info("Background: %dx%d, %.2f s, audio track: %s.",
             bg.width, bg.height, bg.duration, "yes" if bg.has_audio else "no")
    if cfg.fmt == "s":
        aspect_ok, expected = bg.width < bg.height, \
            "portrait 9:16 (width < height, e.g. 1080x1920)"
    else:
        aspect_ok, expected = bg.width > bg.height, \
            "landscape 16:9 (width > height, e.g. 1920x1080)"
    if not aspect_ok:
        raise PipelineError(
            f"Aspect-ratio check failed: format '{cfg.fmt.upper()}' requires "
            f"{expected}, but the background video is {bg.width}x{bg.height}."
        )

    # 3 ── read the script and locate the section marker ─────────────────────
    original = read_text_file(cfg.text_path)
    spoken, marker_raw_idx, marker_spoken_idx = extract_spoken_text(original)
    if marker_raw_idx is None:
        log.info("No %s marker in the script — the overlay image will stay "
                 "visible for the whole narration (so no captions appear).",
                 SECTION_MARKER)
    else:
        log.info("Section marker %s at character %d (character %d of the spoken "
                 "text); %d marker(s) total, the first one is used.",
                 SECTION_MARKER, marker_raw_idx, marker_spoken_idx,
                 original.count(SECTION_MARKER))
    if not spoken.strip():
        raise PipelineError("The text file contains no speakable content.")

    voice = VOICE_BY_GENDER[cfg.gender]
    temp_dir = tempfile.mkdtemp(prefix="narrated_video_")
    log.debug("Temporary directory: %s", temp_dir)
    try:
        # 4 ── TTS narration, then ONE shared decoded timeline ───────────────
        # `spoken` (your original casing) still drives matching, char_index
        # and captions below — only the text actually sent to the speech
        # engine is case-normalised, so ALL-CAPS words are spoken normally
        # instead of being spelled out letter by letter.
        tts_text = normalize_caps_for_tts(spoken)
        tts_mp3_path = os.path.join(temp_dir, "narration.mp3")
        raw_boundaries, submaker_srt = generate_tts(tts_text, voice, tts_mp3_path)

        narration_path = os.path.join(temp_dir, "narration.wav")
        decode_audio_to_wav(tts_mp3_path, narration_path)
        t_audio = probe_duration(narration_path)
        if t_audio <= 0:
            raise PipelineError("The synthesized audio has no measurable duration.")
        log.info("Narration ready: %.3f s, %d TTS word-timing event(s).",
                 t_audio, len(raw_boundaries))
        t_final = t_audio / SPEED_FACTOR
        if SPEED_FACTOR != 1.0:
            log.info("Speed-up x%.2f → the final video will be %.3f s long.",
                     SPEED_FACTOR, t_final)

        # 5 ── word-level alignment against the DECODED audio ────────────────
        if cfg.whisper_align:
            whisper_bounds, backend = whisper_word_boundaries(narration_path)
            trusted = bool(whisper_bounds) and (
                not raw_boundaries
                or len(whisper_bounds) >= int(len(raw_boundaries) * WHISPER_MIN_COVERAGE))
            if trusted:
                boundaries = whisper_bounds
                align_method = backend
                log.info("Whisper re-timed %d word(s) directly from the decoded audio.",
                         len(boundaries))
            else:
                if whisper_bounds:
                    log.warning("Whisper timed only %d of ~%d word(s) — its result "
                                "was discarded.", len(whisper_bounds),
                                len(raw_boundaries))
                else:
                    log.warning("No usable Whisper backend (install one with "
                                "'pip install faster-whisper' for sample-accurate "
                                "sync) — using the TTS word boundaries.")
                boundaries = _calibrate_boundaries_to_audio(raw_boundaries,
                                                            narration_path)
                align_method = "TTS word boundaries (silence-calibrated)"
        else:
            boundaries = _calibrate_boundaries_to_audio(raw_boundaries, narration_path)
            align_method = "TTS word boundaries (silence-calibrated)"

        words = map_word_timings(spoken, boundaries)
        if not words:
            log.warning("No usable word timings — captions will be skipped.")

        srt_text = (_words_to_srt(words) if words else None) or submaker_srt
        if srt_text:
            Path(os.path.join(temp_dir, "word_timings.srt")).write_text(
                srt_text, encoding="utf-8")

        # 6 ── overlay visibility window from the marker position ────────────
        # T_overlay is ALWAYS derived from the TTS word boundaries, never from
        # the (possibly Whisper-sourced) `words` above. edge-tts boundaries
        # are guaranteed to be in lockstep with `spoken` — Whisper's
        # transcript is not: on long, monotone TTS narration it can drift or
        # hallucinate for large stretches while still returning a plausible
        # word COUNT (so the count-based "trusted" check above still passes),
        # which silently corrupts char-index matching and can collapse
        # T_overlay to 0 (marker mapped to a mistimed/hallucinated early
        # word) even though Whisper's timings are still fine to use for the
        # captions below.
        marker_boundaries = _calibrate_boundaries_to_audio(list(raw_boundaries),
                                                            narration_path)
        marker_words = map_word_timings(spoken, marker_boundaries)
        t_overlay = compute_overlay_end(marker_words, marker_spoken_idx, t_audio)
        log.info("T_overlay = %.3f s → main overlay visible from 0 s to %.3f s.",
                 t_overlay, t_overlay)

        # 7 ── caption plan: dynamic 1-3 word cards, frame-snapped ───────────
        caption_words = select_caption_words(words, t_overlay)
        cards = build_caption_cards(caption_words, t_audio, t_overlay)
        log.info("Caption plan: %d of %d words are spoken after the overlay ends "
                 "→ %d card(s) of 1-%d word(s) on a %d fps grid (first caption at "
                 "%.3f s).", len(caption_words), len(words), len(cards),
                 CAPTION_MAX_WORDS, TARGET_FPS,
                 cards[0].start if cards else t_overlay)
        if cards:
            Path(os.path.join(temp_dir, "captions.srt")).write_text(
                _cards_to_srt(cards), encoding="utf-8")
        if len(cards) > 300:
            log.warning("%d caption cards is a lot — encoding will be slow and "
                        "memory-hungry.", len(cards))

        # 8 ── rasterise images ──────────────────────────────────────────────
        font_path = find_font()
        log.info("Caption font: %s", font_path)
        overlay_png = prepare_overlay_image(
            cfg.overlay_path, bg.width, bg.height,
            os.path.join(temp_dir, "overlay_scaled.png"))
        logo_png = prepare_logo_image(cfg.logo_path, os.path.join(temp_dir, "logo.png"))
        atlas_paths = render_caption_cards(cards, font_path, bg.width, bg.height, temp_dir)
        cards = [c for c in cards if c.atlas_index is not None]

        # 9 ── filter graph + main encode ────────────────────────────────────
        mix = cfg.mix_bg_audio
        if mix and not bg.has_audio:
            log.warning("Background-audio mixing was requested but the background "
                        "has no audio track; the narration alone will be used.")
            mix = False
        graph_text, audio_map = build_filter_graph(cards, t_audio, t_overlay,
                                                   mix, bg.has_audio)
        graph_path = os.path.join(temp_dir, "filter_graph.txt")
        Path(graph_path).write_text(graph_text, encoding="utf-8")
        log.debug("Filter graph:\n%s", graph_text)

        out_dir = cfg.output_dir or os.path.dirname(os.path.abspath(cfg.bg_path))
        os.makedirs(out_dir, exist_ok=True)
        stem = re.sub(r"[^\w\-]+", "_",
                      os.path.splitext(os.path.basename(cfg.bg_path))[0]).strip("_") or "video"
        main_path = unique_output_path(out_dir, f"{stem}_final")

        loop_bg = bg.duration < t_audio - 0.05
        if loop_bg:
            log.warning("Background (%.2f s) is shorter than the narration "
                        "(%.2f s) — it will be looped to fill the audio.",
                        bg.duration, t_audio)

        log.info("Compositing main video: %dx%d @ %d fps, %.2f s, overlay 0→%.2f s, "
                 "%d cards.", bg.width, bg.height, TARGET_FPS, t_audio, t_overlay,
                 len(cards))
        core = build_main_command(cfg, narration_path, overlay_png, logo_png,
                                  atlas_paths, graph_path, t_audio, loop_bg, audio_map)
        encode_video(core, t_final, "main composite", main_path)

        final_duration = probe_duration(main_path)
        if abs(final_duration - t_final) > 0.25:
            log.warning("Main output duration is %.3f s (target %.3f s).",
                        final_duration, t_final)
        else:
            log.info("Main output duration verified: %.3f s.", final_duration)

        capture_first_frame(main_path, out_dir)

        # 10 ── trailing footage ─────────────────────────────────────────────
        remaining = bg.duration - t_audio
        tail_path: Optional[str] = None
        if not loop_bg and remaining > TAIL_MIN_SECONDS:
            log.info("Replacing the original background with its unused footage: "
                     "%.2f s beyond the narration.", remaining)
            # The remainder is written next to the original as a .part file
            # and then atomically swapped in under the original's own name.
            tail_path = os.path.abspath(cfg.bg_path)
            export_tail(cfg.bg_path, t_audio, bg, tail_path)
        else:
            log.info("No trailing footage left (%.2f s remain after the "
                     "narration) — the original background was NOT modified.",
                     max(remaining, 0.0))

        _print_summary(main_path, tail_path, t_audio, t_overlay, voice,
                       len(caption_words), len(cards), align_method, started)
    finally:
        if cfg.keep_temp:
            log.info("Temporary files kept for inspection: %s", temp_dir)
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)   # audio, SRTs, PNGs, graph


# ─────────────────────────────── entry point ──────────────────────────────────


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    try:
        require_tools()
        cfg = collect_inputs(args)
    except PipelineError as exc:
        log.error("%s", exc)
        pause_before_exit(not args.no_pause)
        return 1
    except KeyboardInterrupt:
        log.error("Interrupted before anything was rendered.")
        pause_before_exit(not args.no_pause)
        return 130
    try:
        run_pipeline(cfg)
        return 0
    except PipelineError as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.error("Interrupted — temporary files were cleaned up.")
        return 130
    except Exception:                                # noqa: BLE001 — last-resort net
        log.exception("Unexpected error — please report this with the full log.")
        return 1
    finally:
        pause_before_exit(cfg.pause)


if __name__ == "__main__":
    sys.exit(main())