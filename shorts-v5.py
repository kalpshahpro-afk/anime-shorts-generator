#!/usr/bin/env python3
"""Funny Anime Moments Shorts (9:16) + Long-Video (16:9) Generator (v5.0) for Termux.

Pipeline:
1. Fast resume: skips already-rendered videos/clips by default (--overwrite to rebuild).
2. Visual template matching (RGB MAE) for known compilation separators
   (bypass completely with --skip-separators / --ai-only).
3. Optional Tesseract OCR countdown detection (--ocr).
4. Multi-API Gemini exhaustive compilation-entry detection (1 pass per video, cached):
   - Supports multiple API keys via --api-keys, --api-keys-file, GEMINI_API_KEYS,
     GEMINI_API_KEY_1..N, GEMINI_API_KEY, or gemini_keys.txt.
   - Model chain: gemini-helium -> gemini-4-hydrogen -> gemini-3.8-flash.
   - Smart per-(key, model) daily-quota tracking & project-safe File API uploads
     (single proxy encode per video, automatic upload cleanup).
   - Never breaks a single compilation clip into sub-parts:
     * Clips <= max-len (179s) -> individual 9:16 Shorts (1080x1920)
     * Clips >  max-len (179s) -> intact 16:9 long video(s) (1920x1080) + Chapters

Install (Termux):
  pkg install python ffmpeg python-numpy
  pip install --upgrade google-genai
  pkg install tesseract                # only for --ocr

Examples:
  export GEMINI_API_KEYS="KEY1,KEY2,KEY3"
  python shorts-v5.py --skip-separators --merge-long-batch --dry-run
  python shorts-v5.py --skip-separators --merge-long-batch --normalize-audio -y
  python shorts-v5.py --api-keys-file gemini_keys.txt --key-strategy exhaust-key --skip-separators --dry-run
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise SystemExit("NumPy is required. In Termux run: pkg install python-numpy")

# ============================================================
# PATHS AND DEFAULT SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = Path.home() / "storage/downloads/YouTube/Edited"
OUTPUT_DIR = Path.home() / "storage/downloads/YouTube/Results"
TEMPLATE_DIR = BASE_DIR / "separator_templates"
CACHE_DIR = BASE_DIR / ".shorts_cache"
DEFAULT_KEYS_FILE = BASE_DIR / "gemini_keys.txt"

# Visual template matching (black-screen templates are always blocked).
SCAN_FPS = 10
MATCH_WIDTH = 160
MATCH_HEIGHT = 90
MATCH_THRESHOLD = 8.0
MIN_MATCH_DURATION = 0.30
MATCH_GAP_TOLERANCE = 0.20
BOUNDARY_PADDING_BEFORE = 0.05
BOUNDARY_PADDING_AFTER = 0.10
MIN_CONTENT_CLIP_LEN = 5.0
BLACK_FRAME_MEAN_MAX = 6.0
BLACK_FRAME_STD_MAX = 6.0

# Optional OCR countdown detection (--ocr only).
OCR_SAMPLE_FPS = 1
OCR_WIDTH = 960
OCR_MIN_READINGS = 6
OCR_MIN_COUNTDOWN_SECONDS = 5.0
OCR_MAX_GAP_SECONDS = 3.0
OCR_END_PADDING = 1.0
OCR_DEFAULT_WORKERS = 2

# Gemini AI exhaustive compilation-entry detection settings.
# Keeps v4.4 prompt version so existing .shorts_cache/ entries remain valid.
AI_PROMPT_VERSION = "compilation-entry-shorts-and-long-v4.4"
AI_DEFAULT_MODELS = os.environ.get(
    "GEMINI_MODELS",
    "gemini-helium,gemini-4-hydrogen,gemini-3.8-flash",
)
AI_FILE_POLL_SECONDS = 5
AI_FILE_TIMEOUT_SECONDS = 20 * 60
AI_REQUEST_TIMEOUT_SECONDS = 10 * 60
AI_THINKING_LEVEL = "medium"
AI_PROXY_WIDTH = 640
AI_PROXY_FPS = 5
AI_PROXY_CRF = 28
AI_MAX_RETRIES = 3
AI_RETRY_BASE_SECONDS = 25.0

# Manually exclude known interstitials by exact filename (seconds).
# Example: "funny_comp_01.mp4": [(496.92, 542.50)]
EXCLUDE_INTERVALS = {}

# Duration settings (179s cap prevents H.264/AAC rounding past 180s Shorts limit).
TARGET_LEN = 120.0
MIN_SHORT_LEN = 60.0
MAX_SHORT_LEN = 179.0

# Output video/audio settings.
SHORT_WIDTH = 1080
SHORT_HEIGHT = 1920
LONG_WIDTH = 1920
LONG_HEIGHT = 1080
LONG_BATCH_MAX_MINUTES = 20.0
VIDEO_CRF = 23
VIDEO_PRESET = "veryfast"
AUDIO_BITRATE = "192k"
BLUR_STRENGTH = 25
BG_BRIGHTNESS = -0.06  # Subtle darken so foreground anime pops cleanly in 9:16 Shorts.
AUDIO_FADE_MS = 15.0   # Eliminates clicks/pops at clip splice points.

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".m4v", ".webm"}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class AllKeysExhaustedError(RuntimeError):
    """Raised when every configured (API key, model) bucket is exhausted or invalid."""


# ============================================================
# MULTI-API KEY POOL MANAGER
# ============================================================

def mask_api_key(key):
    cleaned = (key or "").strip()
    if len(cleaned) <= 8:
        return "****"
    return f"...{cleaned[-4:]}"


def _parse_key_tokens(raw_text):
    tokens = []
    for line in (raw_text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "#" in stripped:
            stripped = stripped.split("#", 1)[0].strip()
        for part in re.split(r"[,;\s]+", stripped):
            val = part.strip().strip('"').strip("'")
            if val:
                tokens.append(val)
    return tokens


def load_api_keys(args):
    """Collect deduplicated Gemini API keys from CLI flags, env vars, or gemini_keys.txt."""
    raw_keys = []
    sources = []

    if args.api_keys:
        found = _parse_key_tokens(args.api_keys)
        if found:
            raw_keys.extend(found)
            sources.append("--api-keys")

    if args.api_keys_file:
        path = args.api_keys_file.expanduser()
        if not path.is_file():
            raise SystemExit(f"API keys file not found: {path}")
        found = _parse_key_tokens(path.read_text(encoding="utf-8"))
        if found:
            raw_keys.extend(found)
            sources.append(str(path.name))

    env_multi = os.environ.get("GEMINI_API_KEYS", "").strip()
    if env_multi:
        found = _parse_key_tokens(env_multi)
        if found:
            raw_keys.extend(found)
            sources.append("GEMINI_API_KEYS")

    env_single = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_single:
        raw_keys.append(env_single)
        sources.append("GEMINI_API_KEY")

    numbered = []
    for env_name, env_val in os.environ.items():
        match = re.fullmatch(r"GEMINI_API_KEY_(\d+)", env_name)
        if match and env_val.strip():
            numbered.append((int(match.group(1)), env_val.strip()))
    if numbered:
        numbered.sort(key=lambda item: item[0])
        raw_keys.extend(val for _, val in numbered)
        sources.append("GEMINI_API_KEY_1..N")

    if not raw_keys and DEFAULT_KEYS_FILE.is_file():
        found = _parse_key_tokens(DEFAULT_KEYS_FILE.read_text(encoding="utf-8"))
        if found:
            raw_keys.extend(found)
            sources.append(DEFAULT_KEYS_FILE.name)

    deduped = []
    seen = set()
    for key in raw_keys:
        if key not in seen:
            seen.add(key)
            deduped.append(key)

    return deduped, sources


class KeyPool:
    """Manages multiple Gemini API keys and model fallback buckets for a batch run."""

    def __init__(self, raw_keys, models, strategy="best-model", sources=None):
        self.keys = [
            (f"Key #{idx + 1} ({mask_api_key(key)})", key)
            for idx, key in enumerate(raw_keys)
        ]
        self.models = list(models)
        self.strategy = strategy
        self.sources = list(sources or [])
        self.exhausted_pairs = set()   # (key_idx, model)
        self.invalid_keys = set()      # key_idx
        self.usage_counts = {idx: 0 for idx in range(len(self.keys))}
        self.rr_cursor = 0

    def label(self, key_idx):
        return self.keys[key_idx][0]

    def raw_key(self, key_idx):
        return self.keys[key_idx][1]

    def candidate_pairs(self):
        n = len(self.keys)
        if n == 0:
            return []
        if self.strategy == "exhaust-key":
            ordered_keys = [i for i in range(n) if i not in self.invalid_keys]
            return [
                (k, m)
                for k in ordered_keys
                for m in self.models
                if (k, m) not in self.exhausted_pairs
            ]
        # Default: "best-model" (round-robin keys on highest-priority model first)
        rotated = [(self.rr_cursor + offset) % n for offset in range(n)]
        ordered_keys = [i for i in rotated if i not in self.invalid_keys]
        return [
            (k, m)
            for m in self.models
            for k in ordered_keys
            if (k, m) not in self.exhausted_pairs
        ]

    def mark_daily_exhausted(self, key_idx, model):
        self.exhausted_pairs.add((key_idx, model))

    def mark_key_invalid(self, key_idx):
        self.invalid_keys.add(key_idx)

    def record_success(self, key_idx):
        self.usage_counts[key_idx] = self.usage_counts.get(key_idx, 0) + 1
        if self.keys:
            self.rr_cursor = (key_idx + 1) % len(self.keys)

    def print_summary(self):
        if not self.keys:
            return
        total_live = sum(self.usage_counts.values())
        if total_live == 0 and not self.exhausted_pairs and not self.invalid_keys:
            return
        print("\nGEMINI API KEY USAGE SUMMARY")
        print("-" * 68)
        for idx, (lbl, _) in enumerate(self.keys):
            used = self.usage_counts.get(idx, 0)
            notes = []
            if idx in self.invalid_keys:
                notes.append("DISABLED (auth/permission error)")
            else:
                ex_models = [m for m in self.models if (idx, m) in self.exhausted_pairs]
                if ex_models:
                    notes.append(f"daily quota hit: {', '.join(ex_models)}")
            suffix = f" | {'; '.join(notes)}" if notes else ""
            print(f"  {lbl}: {used} live video(s){suffix}")


# ============================================================
# SEGMENT DATA & FORMATTING HELPERS
# ============================================================

def make_segment(start, end, anime="", title="", description="", source="clip"):
    return {
        "start": float(start),
        "end": float(end),
        "anime": str(anime or "").strip(),
        "title": str(title or "").strip(),
        "description": str(description or "").strip(),
        "source": source,
    }


def seg_duration(seg):
    return seg["end"] - seg["start"]


def format_chapter_time(seconds, force_hours=False):
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if force_hours or hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_chapters(long_items):
    """Build YouTube chapter entries for a list of (video_path, seg, has_audio) items."""
    total_dur = sum(seg_duration(seg) for _, seg, _ in long_items)
    force_hours = total_dur >= 3600
    chapters = []
    cursor = 0.0
    for idx, (video_path, seg, _) in enumerate(long_items, 1):
        ts = format_chapter_time(cursor, force_hours=force_hours)
        if seg["anime"] and seg["title"]:
            label = f"[{seg['anime']}] {seg['title']}"
        elif seg["title"]:
            label = seg["title"]
        elif seg["anime"]:
            label = seg["anime"]
        else:
            label = f"Clip {idx} ({video_path.stem})"
        chapters.append({
            "timestamp": ts,
            "offset_seconds": round(cursor, 2),
            "duration_seconds": round(seg_duration(seg), 2),
            "label": label,
            "source_video": video_path.name,
            "source_start": round(seg["start"], 2),
            "source_end": round(seg["end"], 2),
            "anime": seg["anime"],
            "title": seg["title"],
            "description": seg["description"],
        })
        cursor += seg_duration(seg)
    return chapters


# ============================================================
# PROCESS & MEDIA HELPERS
# ============================================================

def run_command(command, capture=True):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=capture,
        errors="replace" if capture else None,
    )
    if result.returncode != 0:
        error = result.stderr[-5000:].strip() if capture and result.stderr else "Command failed."
        raise RuntimeError(error)
    return result


def check_dependencies():
    for program in ("ffmpeg", "ffprobe"):
        if shutil.which(program) is None:
            raise RuntimeError(f"{program} is not installed or not in PATH.")


def get_duration(video):
    result = run_command([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video),
    ])
    duration = float(result.stdout.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid video duration.")
    return duration


def has_audio(video):
    result = run_command([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=index", "-of", "csv=p=0", str(video),
    ])
    return bool(result.stdout.strip())


def short_output_path(output_dir, video, index):
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{video.stem}_short_{index:03d}.mp4"


def long_output_path(output_dir, stem):
    long_dir = output_dir / "long_videos"
    long_dir.mkdir(parents=True, exist_ok=True)
    return long_dir / f"{stem}.mp4"


def is_valid_rendered_file(path):
    """Return True if path exists, is non-empty, and has a valid media duration."""
    if not path.is_file():
        return False
    try:
        if path.stat().st_size <= 0:
            return False
        get_duration(path)
        return True
    except Exception:
        return False


def check_video_already_rendered(output_dir, video):
    """Fast pre-check using saved <stem>_plan.json to skip fully rendered videos."""
    plan_path = output_dir / f"{video.stem}_plan.json"
    if not plan_path.is_file():
        return False, ""
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except Exception:
        return False, ""

    if plan.get("source_video") != video.name:
        return False, ""

    expected_files = []
    shorts = plan.get("shorts") or []
    for item in shorts:
        fname = item.get("expected_filename")
        if not fname:
            return False, ""
        expected_files.append(output_dir / fname)

    long_section = plan.get("long_video_16x9")
    has_long = False
    if isinstance(long_section, dict) and (long_section.get("clip_count") or 0) > 0:
        fname = long_section.get("expected_filename")
        if not fname:
            return False, ""
        expected_files.append(output_dir / fname)
        has_long = True

    if not expected_files:
        return False, ""

    for path in expected_files:
        if not is_valid_rendered_file(path):
            return False, ""

    parts = []
    if shorts:
        parts.append(f"{len(shorts)} Short(s)")
    if has_long:
        parts.append("1 16:9 long video")
    return True, " + ".join(parts)


def is_black_frame(array):
    return (
        float(np.mean(array)) <= BLACK_FRAME_MEAN_MAX
        and float(np.std(array)) <= BLACK_FRAME_STD_MAX
    )


def get_templates():
    templates = []
    for path in sorted(TEMPLATE_DIR.glob("*.npy")):
        if path.stem.lower() in {"black", "black_screen", "blackscreen"}:
            print(f"Ignoring prohibited black-screen template: {path.name}")
            continue
        try:
            array = np.load(path)
        except Exception as exc:
            print(f"WARNING: cannot load template {path.name}: {exc}")
            continue
        if array.shape != (MATCH_HEIGHT, MATCH_WIDTH, 3):
            print(f"WARNING: ignoring invalid template dimensions: {path.name}")
            continue
        if is_black_frame(array):
            print(f"Ignoring near-black template by pixel check: {path.name}")
            continue
        templates.append((path.stem, array.astype(np.int16)))
    return templates


def add_template(video, timestamp, name=None):
    check_dependencies()
    video = Path(video).expanduser()
    if not video.is_file():
        raise FileNotFoundError(video)
    timestamp = float(timestamp)
    duration = get_duration(video)
    if timestamp < 0 or timestamp >= duration:
        raise ValueError(f"Template timestamp must be between 0 and {duration:.2f}s.")
    output = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{timestamp:.3f}", "-i", str(video), "-frames:v", "1",
        "-vf", f"scale={MATCH_WIDTH}:{MATCH_HEIGHT}:flags=area",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    expected = MATCH_WIDTH * MATCH_HEIGHT * 3
    if output.returncode != 0 or len(output.stdout) != expected:
        raise RuntimeError("Could not extract a template frame. Check video and timestamp.")
    image = np.frombuffer(output.stdout, dtype=np.uint8).reshape(
        MATCH_HEIGHT, MATCH_WIDTH, 3
    ).copy()
    if is_black_frame(image):
        raise ValueError(
            "Frame at that timestamp is solid/near-black; pick a visible separator frame."
        )
    safe_name = name or f"template_{int(timestamp * 1000):010d}"
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", safe_name).strip("_")
    if not safe_name or safe_name.lower() in {"black", "black_screen", "blackscreen"}:
        raise ValueError("Choose a non-black-screen template name.")
    destination = TEMPLATE_DIR / f"{safe_name}.npy"
    np.save(destination, image)
    print(f"Saved separator template: {destination}")


# ============================================================
# VISUAL TEMPLATE MATCHING (VECTORIZED)
# ============================================================

def scan_video(video, duration, templates):
    if not templates:
        print("No visual separator templates installed; skipping template scan.")
        return []
    names = [name for name, _ in templates]
    stack = np.stack([arr for _, arr in templates], axis=0)  # (N, H, W, 3) int16

    print("\nScanning video against visual separator templates...")
    print(f"Templates: {', '.join(names)}")
    print(f"Sampling: {SCAN_FPS} FPS at {MATCH_WIDTH}x{MATCH_HEIGHT}; MAE <= {MATCH_THRESHOLD}")

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(video),
        "-vf", f"fps={SCAN_FPS},scale={MATCH_WIDTH}:{MATCH_HEIGHT}:flags=area",
        "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**7)
    frame_bytes = MATCH_WIDTH * MATCH_HEIGHT * 3
    hits = []
    frame_index = 0
    try:
        while True:
            raw = proc.stdout.read(frame_bytes)
            if not raw or len(raw) != frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                MATCH_HEIGHT, MATCH_WIDTH, 3
            ).astype(np.int16)
            scores = np.mean(np.abs(stack - frame), axis=(1, 2, 3))
            best_idx = int(np.argmin(scores))
            best_score = float(scores[best_idx])
            timestamp = frame_index / SCAN_FPS
            if best_score <= MATCH_THRESHOLD:
                hits.append((timestamp, best_score, names[best_idx]))
            frame_index += 1
            if frame_index % (SCAN_FPS * 30) == 0:
                print(f"  Scanned {timestamp:.0f}s / {duration:.0f}s", end="\r", flush=True)
    finally:
        if proc.stdout:
            proc.stdout.close()

    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    code = proc.wait()
    if code != 0:
        raise RuntimeError(stderr[-3000:] or "FFmpeg frame scan failed.")
    print(f"  Scanned {min(frame_index / SCAN_FPS, duration):.1f}s / {duration:.1f}s")
    print(f"Matching frames: {len(hits)}")
    return hits


def hits_to_intervals(hits, duration):
    if not hits:
        return []
    groups = []
    current = [hits[0]]
    for hit in hits[1:]:
        if hit[0] - current[-1][0] <= MATCH_GAP_TOLERANCE + 1.0 / SCAN_FPS:
            current.append(hit)
        else:
            groups.append(current)
            current = [hit]
    groups.append(current)

    intervals = []
    for group in groups:
        first_time, last_time = group[0][0], group[-1][0]
        matched_duration = last_time - first_time + 1.0 / SCAN_FPS
        if matched_duration < MIN_MATCH_DURATION:
            continue
        start = max(0.0, first_time - BOUNDARY_PADDING_BEFORE)
        end = min(duration, last_time + 1.0 / SCAN_FPS + BOUNDARY_PADDING_AFTER)
        if end <= start:
            continue
        intervals.append({
            "start": start,
            "end": end,
            "type": "visual_template",
            "templates": sorted({item[2] for item in group}),
            "score": sum(item[1] for item in group) / len(group),
        })

    merged = []
    for item in intervals:
        if merged and item["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], item["end"])
            merged[-1]["templates"] = sorted(set(merged[-1]["templates"] + item["templates"]))
        else:
            merged.append(item.copy())
    return merged


# ============================================================
# OPTIONAL COUNTDOWN OCR (--ocr ONLY)
# ============================================================

def parse_timer_text(text):
    normalized = text.upper().replace("O", "0").replace("I", "1").replace("L", "1")
    match = re.search(r"(?<!\d)(\d{1,2})\s*[:.]\s*(\d{2})(?!\d)", normalized)
    if not match:
        return None
    minutes, seconds = int(match.group(1)), int(match.group(2))
    if seconds >= 60:
        return None
    return minutes * 60 + seconds


def _ocr_single_frame(item):
    index, frame_path = item
    env = os.environ.copy()
    env["OMP_THREAD_LIMIT"] = "1"
    result = subprocess.run(
        ["tesseract", str(frame_path), "stdout", "--psm", "11"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
        env=env,
    )
    value = parse_timer_text(result.stdout or "")
    return (float(index), value) if value is not None else None


def detect_countdowns_ocr(video, duration, workers=OCR_DEFAULT_WORKERS):
    if shutil.which("tesseract") is None:
        raise RuntimeError("--ocr requires Tesseract. Install it with: pkg install tesseract")
    print(f"\nOCR enabled: scanning at {OCR_SAMPLE_FPS} FPS ({workers} worker(s))...")
    detections = []
    with tempfile.TemporaryDirectory(prefix="shorts_ocr_") as temp_dir:
        pattern = str(Path(temp_dir) / "frame_%06d.jpg")
        run_command([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(video),
            "-vf", f"fps={OCR_SAMPLE_FPS},scale={OCR_WIDTH}:-2",
            "-q:v", "5", pattern,
        ])
        frames = sorted(Path(temp_dir).glob("frame_*.jpg"))
        readings = []
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for outcome in pool.map(_ocr_single_frame, enumerate(frames)):
                done += 1
                if outcome is not None:
                    readings.append(outcome)
                if done % 120 == 0:
                    print(f"  OCR scanned {done}s / {duration:.0f}s", end="\r", flush=True)
        print(f"  OCR scanned {len(frames)} sampled frames.")

    readings.sort(key=lambda x: x[0])
    runs = []
    current = []
    for reading in readings:
        if not current:
            current = [reading]
            continue
        prev_t, prev_value = current[-1]
        t, value = reading
        elapsed = t - prev_t
        plausible = (
            0 < elapsed <= OCR_MAX_GAP_SECONDS
            and 0 < prev_value - value <= elapsed + 3
        )
        if plausible:
            current.append(reading)
        else:
            if len(current) >= OCR_MIN_READINGS:
                runs.append(current)
            current = [reading]
    if len(current) >= OCR_MIN_READINGS:
        runs.append(current)

    for run in runs:
        start_t, start_value = run[0]
        end_t, end_value = run[-1]
        elapsed = end_t - start_t
        drop = start_value - end_value
        if elapsed < OCR_MIN_COUNTDOWN_SECONDS or drop < OCR_MIN_COUNTDOWN_SECONDS:
            continue
        extra_tail = float(end_value) + 0.5 if end_value <= 5 else 0.0
        end = end_t + max(OCR_END_PADDING, extra_tail)
        detections.append({
            "start": max(0.0, start_t - 1.0),
            "end": min(duration, end),
            "type": "countdown_ocr",
            "detail": f"timer {start_value}s -> {end_value}s",
        })

    print(f"OCR countdown sequences detected: {len(detections)}")
    for item in detections:
        print(f"  {item['start']:.2f}s - {item['end']:.2f}s ({item['detail']})")
    return detections


# ============================================================
# EXCLUSIONS & SEGMENT SUBTRACTION
# ============================================================

def manual_exclusions(video, duration):
    result = []
    for start, end in EXCLUDE_INTERVALS.get(video.name, []):
        start, end = max(0.0, float(start)), min(duration, float(end))
        if end > start:
            result.append({"start": start, "end": end, "type": "manual"})
    return result


def merge_exclusions(items, duration):
    valid = []
    for item in items:
        start = max(0.0, float(item["start"]))
        end = min(duration, float(item["end"]))
        if end > start:
            valid.append({**item, "start": start, "end": end})
    valid.sort(key=lambda x: x["start"])
    merged = []
    for item in valid:
        if merged and item["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], item["end"])
            prev_types = merged[-1].get("types", [merged[-1].get("type", "unknown")])
            merged[-1]["types"] = sorted(set(prev_types + [item.get("type", "unknown")]))
        else:
            merged.append({**item, "types": [item.get("type", "unknown")]})
    return merged


def exclusions_to_clips(exclusions, duration):
    clips, cursor = [], 0.0
    for item in exclusions:
        start, end = item["start"], item["end"]
        if start - cursor >= MIN_CONTENT_CLIP_LEN:
            clips.append(make_segment(cursor, start, source="template"))
        cursor = max(cursor, end)
    if duration - cursor >= MIN_CONTENT_CLIP_LEN:
        clips.append(make_segment(cursor, duration, source="template"))
    return clips


def subtract_exclusions_from_segments(segments, exclusions):
    """Remove confirmed interstitial intervals while preserving segment metadata."""
    if not exclusions:
        return segments
    result = []
    ordered = sorted(exclusions, key=lambda item: item["start"])
    for seg in segments:
        seg_start, seg_end = seg["start"], seg["end"]
        cursor = seg_start
        for item in ordered:
            a = max(seg_start, item["start"])
            b = min(seg_end, item["end"])
            if b <= cursor or a >= seg_end:
                continue
            if a - cursor >= MIN_CONTENT_CLIP_LEN:
                result.append({**seg, "start": cursor, "end": a})
            cursor = max(cursor, b)
        if seg_end - cursor >= MIN_CONTENT_CLIP_LEN:
            result.append({**seg, "start": cursor, "end": seg_end})
    return result


# ============================================================
# GEMINI AI: EXHAUSTIVE COMPILATION-ENTRY DETECTOR (MULTI-KEY)
# ============================================================

AI_PROMPT = """This entire video is ALREADY a curated "Funny Anime Moments" compilation edited
without visual separator screens between compilation clips.

YOUR ONLY TASK:
Find the exact start and end timestamp of EVERY COMPILATION CLIP (each whole entry in the
compilation) from 0.0 seconds to the very end of the video. Do NOT cherry-pick highlights.
Do NOT skip any anime clip.

CRITICAL RULE — NEVER BREAK A SINGLE COMPILATION CLIP INTO MULTIPLE PARTS:
- In anime compilations, a SINGLE compilation clip (often 60 to 260+ seconds long) frequently
  contains an edited montage of several short moments, jokes, outfits, or locations from the
  SAME anime cut together by the video editor.
- Keep that ENTIRE same-anime compilation clip together as ONE segment!
- NEVER split a clip just because it is longer than 179 seconds — clips over 179 seconds are
  intentionally kept intact and combined into a separate 16:9 long-form video.
- Mark a boundary ONLY when:
  1. The anime series/show changes to a DIFFERENT anime, OR
  2. There is an explicit compilation-entry transition (such as a new on-screen anime title
     label/watermark appearing, a clip number/title card, a compilation transition effect,
     or a clear full-stop break between two separate compilation entries).
- Inside any clip, ignore camera cuts, scene jumps within the same anime's montage,
  flashbacks, BGM shifts, and brief dark/black frames.
- NEVER treat plain black frames or dark anime shots as separators or exclusions.
- Put ONLY clear non-anime insertions into "exclusions": channel intros, "Like & Subscribe"
  outros, countdown screens, sponsor reads, or channel bumpers.

COMPLETE COVERAGE REQUIREMENT:
- Every second from 0.0 to the video's end must be accounted for in either "segments" or
  "exclusions" with NO unlabelled gaps and NO overlaps.
- Give precise timestamps (to 0.1s where possible) at the exact cut frame.

Return ONLY valid JSON in this exact shape (no markdown fences or commentary):
{
  "segments": [
    {
      "start": 0.0,
      "end": 148.5,
      "anime": "Anime title or Unknown",
      "title": "Short catchy YouTube title (max 60 chars, no hashtags)",
      "description": "One-sentence summary of this compilation clip"
    }
  ],
  "exclusions": [
    {
      "start": 496.9,
      "end": 542.5,
      "reason": "channel subscribe bumper / countdown interstitial"
    }
  ]
}
"""


def extract_response_text(response):
    """Extract only final non-thought text parts (avoids SDK non-text part warnings)."""
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        chunks = []
        for part in parts:
            if getattr(part, "thought", False):
                continue
            txt = getattr(part, "text", None)
            if txt:
                chunks.append(txt)
        if chunks:
            return "".join(chunks).strip()
    return (getattr(response, "text", None) or "").strip()


def extract_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError("Gemini did not return a JSON object.")
        return json.loads(match.group(0))


def normalize_ai_response(payload, duration):
    raw = payload.get("segments") if isinstance(payload, dict) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError("Gemini response has no non-empty 'segments' list.")

    parsed = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(start) or not math.isfinite(end):
            continue
        start = max(0.0, min(duration, start))
        end = max(0.0, min(duration, end))
        if end - start < MIN_CONTENT_CLIP_LEN:
            continue
        parsed.append(make_segment(
            start,
            end,
            anime=item.get("anime", ""),
            title=item.get("title", ""),
            description=item.get("description", ""),
            source="ai",
        ))
    parsed.sort(key=lambda s: (s["start"], s["end"]))
    if not parsed:
        raise ValueError("Gemini returned no valid segments.")

    normalized = []
    cursor = 0.0
    for seg in parsed:
        start, end = seg["start"], seg["end"]
        if end <= cursor:
            continue
        if start > cursor:
            normalized.append(make_segment(
                cursor, start, description="Unlabelled gap (AI did not label this span)", source="gap_fill"
            ))
            cursor = start
        if start < cursor:
            start = cursor
        if end - start >= MIN_CONTENT_CLIP_LEN:
            normalized.append({**seg, "start": start, "end": end})
            cursor = end
    if cursor < duration:
        normalized.append(make_segment(
            cursor, duration, description="Unlabelled tail (AI did not label this span)", source="gap_fill"
        ))
    if not normalized:
        raise ValueError("Could not normalize Gemini segments.")

    compact = []
    for seg in normalized:
        if compact and seg_duration(seg) < MIN_CONTENT_CLIP_LEN:
            compact[-1] = {**compact[-1], "end": seg["end"]}
        else:
            compact.append(seg)
    if compact[0]["start"] > 0:
        if compact[0]["start"] < MIN_CONTENT_CLIP_LEN:
            compact[0] = {**compact[0], "start": 0.0}
        else:
            compact.insert(0, make_segment(0.0, compact[0]["start"], description="Opening gap", source="gap_fill"))
    if compact[-1]["end"] < duration:
        if duration - compact[-1]["end"] < MIN_CONTENT_CLIP_LEN:
            compact[-1] = {**compact[-1], "end": duration}
        else:
            compact.append(make_segment(compact[-1]["end"], duration, description="Ending gap", source="gap_fill"))

    ai_exclusions = []
    raw_exclusions = payload.get("exclusions", []) if isinstance(payload, dict) else []
    if isinstance(raw_exclusions, list):
        for item in raw_exclusions:
            if not isinstance(item, dict):
                continue
            try:
                a = max(0.0, min(duration, float(item["start"])))
                b = max(0.0, min(duration, float(item["end"])))
            except (KeyError, TypeError, ValueError):
                continue
            reason = str(item.get("reason", "AI-identified interstitial"))[:160]
            if 0.5 <= b - a <= 180.0:
                ai_exclusions.append({
                    "start": a, "end": b, "type": "ai_interstitial", "detail": reason
                })
    return compact, ai_exclusions


def build_ai_proxy(video, audio_available, temp_dir):
    """Create a compact subtitle-readable proxy with an ASCII-safe filename."""
    proxy = Path(temp_dir) / "ai_proxy.mp4"
    print(f"\nBuilding lightweight AI proxy ({AI_PROXY_WIDTH}px @ {AI_PROXY_FPS} FPS)...")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(video),
        "-vf", f"fps={AI_PROXY_FPS},scale='min({AI_PROXY_WIDTH},iw)':-2",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", str(AI_PROXY_CRF),
        "-pix_fmt", "yuv420p",
    ]
    if audio_available:
        command += ["-c:a", "aac", "-ac", "1", "-b:a", "64k"]
    else:
        command += ["-an"]
    command += ["-movflags", "+faststart", str(proxy)]
    run_command(command, capture=True)
    orig_mb = video.stat().st_size / (1024 * 1024)
    proxy_mb = proxy.stat().st_size / (1024 * 1024)
    print(f"Proxy ready: {proxy_mb:.1f} MB (down from {orig_mb:.1f} MB)")
    return proxy


def ai_cache_path(video):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", video.name)
    return CACHE_DIR / f"{safe}.ai_cache.json"


def load_ai_cache(video, duration):
    path = ai_cache_path(video)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        stat = video.stat()
        if (
            data.get("prompt_version") == AI_PROMPT_VERSION
            and data.get("size") == stat.st_size
            and data.get("mtime") == int(stat.st_mtime)
        ):
            segments, ai_exclusions = normalize_ai_response(data["payload"], duration)
            model = data.get("model", "cached")
            print(f"\nLoaded cached Gemini clip boundaries ({model}): {len(segments)} clips.")
            return segments, ai_exclusions, f"{model} (cached)", False
    except Exception:
        return None
    return None


def save_ai_cache(video, model, payload):
    stat = video.stat()
    data = {
        "prompt_version": AI_PROMPT_VERSION,
        "video": video.name,
        "size": stat.st_size,
        "mtime": int(stat.st_mtime),
        "model": model,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "payload": payload,
    }
    ai_cache_path(video).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_genai_config(types, use_thinking=True):
    kwargs = {
        "response_mime_type": "application/json",
    }
    if use_thinking and AI_THINKING_LEVEL:
        try:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=AI_THINKING_LEVEL)
        except Exception:
            pass
    return types.GenerateContentConfig(**kwargs)


def _is_daily_quota_error(exc):
    msg = str(exc).lower()
    if "perday" in msg or "per day" in msg or "requests per day" in msg:
        return True
    match = re.search(r"retrydelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg)
    if match and float(match.group(1)) >= 120.0:
        return True
    return False


def _is_auth_error(exc):
    msg = str(exc).lower()
    auth_tokens = (
        "api_key_invalid", "api key not valid", "invalid api key",
        "401", "unauthenticated", "403", "permission_denied",
        "permission denied", "has not been used in project",
        "consumer_suspended", "key expired",
    )
    return any(tok in msg for tok in auth_tokens)


def _is_retryable_ai_error(exc):
    if _is_daily_quota_error(exc) or _is_auth_error(exc):
        return False
    if isinstance(exc, (OSError, ConnectionError, TimeoutError)):
        return True
    msg = str(exc).lower()
    if "thinking" in msg or "invalid_argument" in msg:
        return False
    retry_tokens = (
        "429", "resource_exhausted", "rate limit", "too many requests",
        "500", "502", "503", "504", "unavailable", "overloaded",
        "timed out", "timeout", "deadline", "connection", "aborted",
        "reset by peer", "broken pipe", "errno 103", "errno 104", "eof", "ssl",
    )
    return any(tok in msg for tok in retry_tokens)


def _create_genai_client(genai, types, api_key):
    try:
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=AI_REQUEST_TIMEOUT_SECONDS * 1000),
        )
    except TypeError:
        return genai.Client(api_key=api_key)


def _close_genai_client(client):
    try:
        if client is not None and hasattr(client, "close"):
            client.close()
    except Exception:
        pass


def _upload_and_wait(client, file_path, key_label):
    uploaded = None
    for attempt in range(AI_MAX_RETRIES + 1):
        try:
            print(f"Uploading video to Gemini File API ({key_label})...")
            uploaded = client.files.upload(file=str(file_path))
            break
        except Exception as exc:
            if attempt >= AI_MAX_RETRIES or not _is_retryable_ai_error(exc):
                raise
            wait_s = 10.0 * (2 ** attempt)
            print(
                f"  Upload interrupted ({exc}); "
                f"retrying in {wait_s:.0f}s ({attempt + 1}/{AI_MAX_RETRIES})..."
            )
            time.sleep(wait_s)

    deadline = time.time() + AI_FILE_TIMEOUT_SECONDS
    poll_errors = 0
    while True:
        state = getattr(getattr(uploaded, "state", None), "name", str(getattr(uploaded, "state", ""))).upper()
        if state == "ACTIVE":
            return uploaded
        if state == "FAILED":
            raise RuntimeError("Gemini video file processing failed.")
        if time.time() >= deadline:
            raise TimeoutError("Timed out waiting for Gemini to process the uploaded video.")
        print(f"  Gemini file state ({key_label}): {state or 'PROCESSING'}; waiting...")
        time.sleep(AI_FILE_POLL_SECONDS)
        try:
            uploaded = client.files.get(name=uploaded.name)
            poll_errors = 0
        except Exception as exc:
            poll_errors += 1
            if poll_errors > AI_MAX_RETRIES or not _is_retryable_ai_error(exc):
                raise
            print(f"  Poll glitch ({exc}); retrying...")


def _call_gemini_with_retry(client, model, contents, config):
    for attempt in range(AI_MAX_RETRIES + 1):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            if attempt >= AI_MAX_RETRIES or not _is_retryable_ai_error(exc):
                raise
            wait_s = AI_RETRY_BASE_SECONDS * (2 ** attempt)
            print(
                f"  Rate limit / transient API error ({type(exc).__name__}); "
                f"retrying in {wait_s:.0f}s ({attempt + 1}/{AI_MAX_RETRIES})..."
            )
            time.sleep(wait_s)


def gemini_segments(video, duration, audio_available, args, key_pool):
    if not args.refresh_ai:
        cached = load_ai_cache(video, duration)
        if cached is not None:
            return cached

    if not key_pool.keys:
        raise RuntimeError(
            "No Gemini API key configured. Export GEMINI_API_KEYS=\"KEY1,KEY2\" "
            "(or GEMINI_API_KEY), pass --api-keys / --api-keys-file, or create gemini_keys.txt."
        )

    candidates = key_pool.candidate_pairs()
    if not candidates:
        raise AllKeysExhaustedError(
            "All configured (API key, model) buckets have hit daily quota or failed auth. "
            "Re-run after quota reset; previously analyzed videos are cached."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "Gemini SDK missing. Install with: pip install --upgrade google-genai"
        ) from exc

    active_clients = {}   # key_idx -> genai.Client
    active_uploads = {}   # key_idx -> uploaded file object
    failed_uploads = set()
    errors = []

    with tempfile.TemporaryDirectory(prefix="shorts_proxy_") as temp_dir:
        if args.no_proxy:
            if video.name.isascii():
                upload_source = video
            else:
                ext = video.suffix.lower() if video.suffix.isascii() else ".mp4"
                upload_source = Path(temp_dir) / f"upload_source{ext}"
                try:
                    upload_source.symlink_to(video.resolve())
                except OSError:
                    shutil.copy2(video, upload_source)
        else:
            upload_source = build_ai_proxy(video, audio_available, temp_dir)

        prompt = AI_PROMPT + f"\nActual video duration: {duration:.3f} seconds."

        try:
            for key_idx, model in candidates:
                if key_idx in key_pool.invalid_keys or key_idx in failed_uploads:
                    continue
                if (key_idx, model) in key_pool.exhausted_pairs:
                    continue

                key_label = key_pool.label(key_idx)

                # Lazily upload to this key's Google Cloud project once per video.
                if key_idx not in active_uploads:
                    client = _create_genai_client(genai, types, key_pool.raw_key(key_idx))
                    active_clients[key_idx] = client
                    try:
                        active_uploads[key_idx] = _upload_and_wait(client, upload_source, key_label)
                    except Exception as exc:
                        msg = str(exc)
                        if _is_auth_error(exc):
                            key_pool.mark_key_invalid(key_idx)
                            print(f"  {key_label} failed auth/permission; disabling key for this run.")
                        else:
                            failed_uploads.add(key_idx)
                            print(f"  Upload failed on {key_label}: {msg}")
                        errors.append(f"{key_label} upload: {msg}")
                        _close_genai_client(active_clients.pop(key_idx, None))
                        continue

                client = active_clients[key_idx]
                uploaded = active_uploads[key_idx]

                for use_thinking in (True, False):
                    try:
                        tag = (
                            f"{model} [{key_label}] (thinking={AI_THINKING_LEVEL})"
                            if use_thinking
                            else f"{model} [{key_label}]"
                        )
                        print(f"\nAnalyzing with {tag}...")
                        config = _build_genai_config(types, use_thinking=use_thinking)
                        response = _call_gemini_with_retry(client, model, [uploaded, prompt], config)
                        raw_text = extract_response_text(response)
                        if not raw_text:
                            raise ValueError("Empty response text from Gemini.")
                        payload = extract_json(raw_text)
                        segments, ai_exclusions = normalize_ai_response(payload, duration)
                        save_ai_cache(video, model, payload)
                        key_pool.record_success(key_idx)
                        print(f"AI boundary detection succeeded with {model} [{key_label}]: {len(segments)} clips.")
                        if ai_exclusions:
                            print(f"AI identified {len(ai_exclusions)} non-anime interstitial(s).")
                        return segments, ai_exclusions, f"{model} ({key_label})", True
                    except Exception as exc:
                        msg = str(exc)
                        if use_thinking and "thinking" in msg.lower():
                            print("  Model rejected thinking config; retrying without it...")
                            continue
                        if _is_daily_quota_error(exc):
                            key_pool.mark_daily_exhausted(key_idx, model)
                            print(
                                f"  Daily quota reached for {model} on {key_label}; "
                                "switching to next available key/model..."
                            )
                        elif _is_auth_error(exc):
                            key_pool.mark_key_invalid(key_idx)
                            print(f"  Auth/permission error on {key_label}; disabling key for this run.")
                        else:
                            print(f"  Failed on {model} [{key_label}]: {msg}")
                        errors.append(f"{key_label}/{model}: {msg}")
                        break

            if not key_pool.candidate_pairs():
                raise AllKeysExhaustedError(
                    "All configured (API key, model) buckets hit daily quota or auth errors. "
                    "Re-run after quota reset."
                )
            raise RuntimeError("Gemini failed across available keys/models. " + " | ".join(errors[-4:]))
        finally:
            for key_idx, uploaded in list(active_uploads.items()):
                client = active_clients.get(key_idx)
                if client is not None:
                    try:
                        client.files.delete(name=uploaded.name)
                        print(f"Deleted temporary Gemini upload ({key_pool.label(key_idx)}).")
                    except Exception:
                        print(f"Note: could not delete temporary upload ({key_pool.label(key_idx)}); 48h auto-expiry applies.")
            for client in active_clients.values():
                _close_genai_client(client)


# ============================================================
# SHORT PACKING (ONLY CLIPS <= max_len; >max_len GO TO 16:9 LONG)
# ============================================================

def one_clip_per_short(clips):
    """Turn every individual <=max_len clip into its own standalone Short."""
    groups = [[seg] for seg in clips]
    previous_end = -1.0
    for seg in clips:
        if seg["start"] < previous_end - 0.001:
            raise RuntimeError("Overlapping source footage detected.")
        previous_end = seg["end"]
    return groups, clips, [], 0


def _span_duration(clips, start_idx, end_idx):
    return sum(seg_duration(clips[k]) for k in range(start_idx, end_idx + 1))


def _rescue_unused_clips(clips, spans, min_len, max_len):
    n = len(clips)
    working = [[a, b] for a, b in spans]

    unused_runs = []
    cursor = 0
    for a, b in working:
        if cursor < a:
            unused_runs.append((cursor, a - 1))
        cursor = b + 1
    if cursor < n:
        unused_runs.append((cursor, n - 1))

    if not unused_runs:
        return working, 0

    absorb_threshold = min(25.0, min_len * 0.6)
    rescued_count = 0

    for u_start, u_end in unused_runs:
        run_dur = _span_duration(clips, u_start, u_end)
        rescued_count += (u_end - u_start + 1)

        absorbed = False
        if run_dur < absorb_threshold:
            candidates = []
            for idx, (sa, sb) in enumerate(working):
                if sb == u_start - 1:
                    dur = _span_duration(clips, sa, sb)
                    if dur + run_dur <= max_len + 0.001:
                        candidates.append((dur, "left", idx))
                elif sa == u_end + 1:
                    dur = _span_duration(clips, sa, sb)
                    if dur + run_dur <= max_len + 0.001:
                        candidates.append((dur, "right", idx))
            if candidates:
                candidates.sort(key=lambda x: x[0])
                _, side, idx = candidates[0]
                if side == "left":
                    working[idx][1] = u_end
                else:
                    working[idx][0] = u_start
                absorbed = True

        if not absorbed:
            chunk_start = u_start
            chunk_dur = 0.0
            for k in range(u_start, u_end + 1):
                d = seg_duration(clips[k])
                if k > chunk_start and chunk_dur + d > max_len + 0.001:
                    working.append([chunk_start, k - 1])
                    chunk_start = k
                    chunk_dur = d
                else:
                    chunk_dur += d
            working.append([chunk_start, u_end])

    working.sort(key=lambda s: s[0])
    return working, rescued_count


def group_into_shorts(clips, min_len, target_len, max_len, standalone_after, strict_min_len=False):
    n = len(clips)
    dp = [None] * (n + 1)
    dp[n] = (0.0, 0.0, 0, [])

    def better(candidate, current):
        if current is None:
            return True
        if candidate[0] > current[0] + 0.001:
            return True
        if candidate[0] < current[0] - 0.001:
            return False
        if candidate[1] < current[1] - 0.001:
            return True
        if candidate[1] > current[1] + 0.001:
            return False
        return candidate[2] > current[2]

    for i in range(n - 1, -1, -1):
        first_len = seg_duration(clips[i])
        best = dp[i + 1]
        if first_len > standalone_after:
            if first_len <= max_len:
                future = dp[i + 1]
                candidate = (
                    first_len + future[0],
                    abs(first_len - target_len) + future[1],
                    1 + future[2],
                    [(i, i)] + future[3],
                )
                if better(candidate, best):
                    best = candidate
            dp[i] = best
            continue

        total = 0.0
        for j in range(i, n):
            clip_len = seg_duration(clips[j])
            if clip_len > standalone_after:
                break
            total += clip_len
            if total > max_len + 0.001:
                break
            if total < min_len:
                continue
            future = dp[j + 1]
            candidate = (
                total + future[0],
                abs(total - target_len) + future[1],
                1 + future[2],
                [(i, j)] + future[3],
            )
            if better(candidate, best):
                best = candidate
        dp[i] = best

    spans = dp[0][3]
    rescued = 0
    if not strict_min_len:
        spans, rescued = _rescue_unused_clips(clips, spans, min_len, max_len)

    groups = [clips[a : b + 1] for a, b in spans]
    used_indices = {k for a, b in spans for k in range(a, b + 1)}
    unused_clips = [clips[k] for k in range(n) if k not in used_indices]

    previous_end = -1.0
    for group in groups:
        for seg in group:
            if seg["start"] < previous_end - 0.001:
                raise RuntimeError("Overlapping source footage detected.")
            previous_end = seg["end"]
    return groups, clips, unused_clips, rescued


def chunk_long_batch_items(items, max_seconds):
    """Split a batch pool of >179s clips into chronological 16:9 videos (<= max_seconds each)."""
    if not items:
        return []
    chunks = []
    current = []
    cur_dur = 0.0
    for item in items:
        d = seg_duration(item[1])
        if current and cur_dur + d > max_seconds:
            chunks.append(current)
            current = [item]
            cur_dur = d
        else:
            current.append(item)
            cur_dur += d
    if current:
        chunks.append(current)
    return chunks


# ============================================================
# PLAN DISPLAY & METADATA
# ============================================================

def summarize_group_metadata(group):
    animes = []
    titles = []
    for seg in group:
        if seg["anime"] and seg["anime"].lower() != "unknown" and seg["anime"] not in animes:
            animes.append(seg["anime"])
        if seg["title"]:
            titles.append(seg["title"])
    suggested_title = titles[0] if len(titles) == 1 else (
        f"Funny Anime Moments ({', '.join(animes[:2])})" if animes else "Funny Anime Moments"
    )
    return {
        "suggested_title": suggested_title,
        "animes": animes,
    }


def show_video_plan(groups, long_items, mode, total_short_clips, unused_clips, rescued, args, single_clip_mode):
    print("\nGENERATED OUTPUT PLAN")
    print("=" * 68)
    shorts_used = 0.0
    if groups:
        print(f"[9:16 SHORTS — {SHORT_WIDTH}x{SHORT_HEIGHT}]")
        for index, group in enumerate(groups, 1):
            length = sum(seg_duration(seg) for seg in group)
            shorts_used += length
            meta = summarize_group_metadata(group)
            spans = ", ".join(f"{s['start']:.1f}-{s['end']:.1f}s" for s in group)
            print(f"Short {index:03d}: {length:.1f}s | {len(group)} clip(s)")
            if meta["animes"] or meta["suggested_title"] != "Funny Anime Moments":
                anime_tag = f"[{', '.join(meta['animes'])}] " if meta["animes"] else ""
                print(f"  Title: {anime_tag}{meta['suggested_title']}")
            print(f"  Parts: {spans}")
            for seg in group:
                if seg["description"]:
                    print(f"    - {seg['description']}")
    else:
        print(f"[9:16 SHORTS] None (no clips <= {args.max_len:.0f}s)")

    long_used = sum(seg_duration(seg) for _, seg, _ in long_items)
    if long_items:
        mode_note = "queued for batch 16:9 compilation" if args.merge_long_batch else f"{args.long_width}x{args.long_height} 16:9 video"
        print(f"\n[16:9 LONG VIDEO ({mode_note}) — {long_used:.1f}s ({long_used / 60:.2f} min), {len(long_items)} clip(s)]")
        chapters = build_chapters(long_items)
        for ch in chapters:
            print(f"  {ch['timestamp']} {ch['label']} ({ch['duration_seconds']:.1f}s | src {ch['source_start']:.1f}-{ch['source_end']:.1f}s)")
    else:
        print(f"\n[16:9 LONG VIDEO] None (no clips > {args.max_len:.0f}s)")

    print("=" * 68)
    print(f"Detection mode: {mode}")
    print(f"Shorts: {len(groups)} ({shorts_used:.1f}s) | Long 16:9 clips: {len(long_items)} ({long_used:.1f}s)")
    if unused_clips:
        print(f"Unused short clips (--strict-min-len): {len(unused_clips)}")
    elif rescued:
        print(f"Leftover short clips rescued: {rescued}")
    total_all = shorts_used + long_used
    print(f"Total content footage used: {total_all:.1f}s ({total_all / 60:.2f} min)")


def write_chapters_file(video_output_path, chapters):
    chapters_path = video_output_path.with_name(video_output_path.stem + "_chapters.txt")
    lines = [f"{ch['timestamp']} {ch['label']}" for ch in chapters]
    chapters_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"YouTube chapters saved: {chapters_path}")
    return chapters_path


def write_plan_metadata(output_dir, video, groups, long_items, mode, single_clip_mode, merge_long_batch):
    plan_path = output_dir / f"{video.stem}_plan.json"
    short_entries = []
    for index, group in enumerate(groups, 1):
        meta = summarize_group_metadata(group)
        short_entries.append({
            "short_index": index,
            "expected_filename": f"{video.stem}_short_{index:03d}.mp4",
            "duration_seconds": round(sum(seg_duration(s) for s in group), 2),
            **meta,
            "clips": [
                {
                    "start": round(s["start"], 2),
                    "end": round(s["end"], 2),
                    "anime": s["anime"],
                    "title": s["title"],
                    "description": s["description"],
                }
                for s in group
            ],
        })

    long_section = None
    if long_items:
        chapters = build_chapters(long_items)
        long_section = {
            "mode": "merged_into_batch_long_video" if merge_long_batch else "per_video_16x9",
            "expected_filename": None if merge_long_batch else f"long_videos/{video.stem}_long.mp4",
            "total_duration_seconds": round(sum(seg_duration(s) for _, s, _ in long_items), 2),
            "clip_count": len(long_items),
            "chapters": chapters,
        }

    plan_path.write_text(
        json.dumps(
            {
                "source_video": video.name,
                "mode": mode,
                "shorts_layout": "one_clip_per_short" if single_clip_mode else "grouped",
                "shorts": short_entries,
                "long_video_16x9": long_section,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Plan metadata saved: {plan_path}")


# ============================================================
# FAST RENDERERS: 9:16 SHORTS & 16:9 LONG VIDEO
# ============================================================

def render_short(video, output, group, audio_available, args):
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    filters = []
    concat_inputs = []
    fade_s = max(0.0, args.fade_ms / 1000.0)

    for idx, seg in enumerate(group):
        dur = seg_duration(seg)
        command += ["-ss", f"{seg['start']:.6f}", "-t", f"{dur:.6f}", "-i", str(video)]
        filters.append(f"[{idx}:v]setpts=PTS-STARTPTS,setsar=1,format=yuv420p[v{idx}]")
        if audio_available:
            af = f"[{idx}:a:0]asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0"
            if fade_s > 0.0 and dur > fade_s * 3.0:
                fade_out_start = max(0.0, dur - fade_s)
                af += f",afade=t=in:st=0:d={fade_s:.4f},afade=t=out:st={fade_out_start:.4f}:d={fade_s:.4f}"
            af += f"[a{idx}]"
            filters.append(af)
            concat_inputs.extend([f"[v{idx}]", f"[a{idx}]"])
        else:
            concat_inputs.append(f"[v{idx}]")

    if len(group) == 1:
        base_v = "[v0]"
        base_a = "[a0]" if audio_available else None
    elif audio_available:
        filters.append("".join(concat_inputs) + f"concat=n={len(group)}:v=1:a=1[basev][basea]")
        base_v, base_a = "[basev]", "[basea]"
    else:
        filters.append("".join(concat_inputs) + f"concat=n={len(group)}:v=1:a=0[basev]")
        base_v, base_a = "[basev]", None

    bg_w = max(64, (SHORT_WIDTH // 4) // 2 * 2)
    bg_h = max(64, (SHORT_HEIGHT // 4) // 2 * 2)
    bg_blur = max(2, min(round(BLUR_STRENGTH / 3), min(bg_w, bg_h) // 4 - 1))
    bg_eq = f",eq=brightness={args.bg_brightness:.3f}" if abs(args.bg_brightness) > 1e-4 else ""

    filters.append(
        f"{base_v}split=2[bg][fg];"
        f"[bg]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,"
        f"crop={bg_w}:{bg_h},boxblur={bg_blur}:2{bg_eq},"
        f"scale={SHORT_WIDTH}:{SHORT_HEIGHT}:flags=bilinear,setsar=1[bgout];"
        f"[fg]scale={SHORT_WIDTH}:{SHORT_HEIGHT}:force_original_aspect_ratio=decrease:flags=lanczos,"
        "setsar=1[fgout];"
        "[bgout][fgout]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p[vout]"
    )

    audio_map = base_a
    if audio_available and args.normalize_audio:
        filters.append(f"{base_a}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[audioout]")
        audio_map = "[audioout]"

    command += ["-filter_complex", ";".join(filters), "-map", "[vout]"]
    if audio_available and audio_map:
        command += ["-map", audio_map, "-c:a", "aac", "-b:a", AUDIO_BITRATE]
    command += [
        "-c:v", "libx264", "-preset", VIDEO_PRESET, "-crf", str(VIDEO_CRF),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    run_command(command, capture=True)


def render_long_video_16x9(output, long_items, args):
    """Combine >max_len clips chronologically into a clean 16:9 HD video (supports multi-file)."""
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    filters = []
    concat_inputs = []
    fade_s = max(0.0, args.fade_ms / 1000.0)
    any_audio = any(aud for _, _, aud in long_items)
    multi_source = len({str(v) for v, _, _ in long_items}) > 1
    fps_filter = ",fps=30" if multi_source else ""
    w, h = args.long_width, args.long_height

    for idx, (video_path, seg, clip_has_audio) in enumerate(long_items):
        dur = seg_duration(seg)
        command += ["-ss", f"{seg['start']:.6f}", "-t", f"{dur:.6f}", "-i", str(video_path)]
        filters.append(
            f"[{idx}:v]setpts=PTS-STARTPTS,"
            f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,"
            f"setsar=1{fps_filter},format=yuv420p[v{idx}]"
        )
        if any_audio:
            if clip_has_audio:
                af = (
                    f"[{idx}:a:0]asetpts=PTS-STARTPTS,"
                    f"aresample=48000:async=1:first_pts=0,"
                    f"aformat=sample_rates=48000:channel_layouts=stereo"
                )
                if fade_s > 0.0 and dur > fade_s * 3.0:
                    fade_out_start = max(0.0, dur - fade_s)
                    af += f",afade=t=in:st=0:d={fade_s:.4f},afade=t=out:st={fade_out_start:.4f}:d={fade_s:.4f}"
                af += f"[a{idx}]"
            else:
                af = (
                    f"anullsrc=channel_layout=stereo:sample_rate=48000,"
                    f"atrim=duration={dur:.6f},asetpts=PTS-STARTPTS[a{idx}]"
                )
            filters.append(af)
            concat_inputs.extend([f"[v{idx}]", f"[a{idx}]"])
        else:
            concat_inputs.append(f"[v{idx}]")

    if len(long_items) == 1:
        v_map = "[v0]"
        a_base = "[a0]" if any_audio else None
    elif any_audio:
        filters.append("".join(concat_inputs) + f"concat=n={len(long_items)}:v=1:a=1[vout][basea]")
        v_map, a_base = "[vout]", "[basea]"
    else:
        filters.append("".join(concat_inputs) + f"concat=n={len(long_items)}:v=1:a=0[vout]")
        v_map, a_base = "[vout]", None

    audio_map = a_base
    if any_audio and args.normalize_audio:
        filters.append(f"{a_base}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[audioout]")
        audio_map = "[audioout]"

    command += ["-filter_complex", ";".join(filters), "-map", v_map]
    if any_audio and audio_map:
        command += ["-map", audio_map, "-c:a", "aac", "-b:a", AUDIO_BITRATE]
    command += [
        "-c:v", "libx264", "-preset", VIDEO_PRESET, "-crf", str(VIDEO_CRF),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    run_command(command, capture=True)


# ============================================================
# MAIN VIDEO PROCESSING
# ============================================================

def process_video(video, templates, args, key_pool):
    print("\n" + "=" * 68)
    print(f"PROCESSING: {video.name}")
    print("=" * 68)

    # Fast whole-video skip if every planned output is already rendered and valid.
    if not args.overwrite and not args.dry_run and not args.refresh_ai and not args.merge_long_batch:
        already_done, summary = check_video_already_rendered(args.output_dir, video)
        if already_done:
            print(f"SKIPPED (already rendered): {summary} found in {args.output_dir}")
            print("Pass --overwrite to re-render existing outputs.")
            return False, []

    duration = get_duration(video)
    audio_available = has_audio(video)
    print(f"Duration: {duration:.2f}s ({duration / 60:.2f} min)")
    print(f"Audio: {'available' if audio_available else 'none'}")

    exclusions = manual_exclusions(video, duration)
    if exclusions:
        print(f"Manual exclusion intervals: {len(exclusions)}")

    if args.skip_separators:
        print("Skipping visual separator check (--skip-separators); going directly to Gemini AI.")
        visual_separators = []
    else:
        hits = scan_video(video, duration, templates)
        visual_separators = hits_to_intervals(hits, duration)
        if visual_separators:
            print(f"Visual template separators found: {len(visual_separators)}")

    if args.ocr:
        exclusions.extend(detect_countdowns_ocr(video, duration, workers=args.ocr_workers))

    used_gemini = False
    used_live_api = False

    if visual_separators:
        all_exclusions = merge_exclusions(exclusions + visual_separators, duration)
        print("\nEXCLUDED INTERVALS")
        for index, item in enumerate(all_exclusions, 1):
            print(f"{index:02d}. {item['start']:.2f}-{item['end']:.2f}s ({','.join(item['types'])})")
        clips = exclusions_to_clips(all_exclusions, duration)
        mode = "visual template separators" + (" + OCR" if args.ocr else "")
    else:
        if not args.skip_separators:
            print("\nNo visual template separators found; proceeding to Gemini AI.")
        clips, ai_exclusions, model, used_live_api = gemini_segments(
            video, duration, audio_available, args, key_pool
        )
        mode = f"Gemini AI ({model})"
        used_gemini = True

        post_exclusions = merge_exclusions(exclusions + ai_exclusions, duration)
        if post_exclusions:
            print("\nRemoving manual/OCR/AI-identified non-anime interstitials:")
            for item in post_exclusions:
                print(f"  {item['start']:.2f}-{item['end']:.2f}s ({','.join(item['types'])})")
            clips = subtract_exclusions_from_segments(clips, post_exclusions)

        if args.ocr:
            mode += " + OCR"

    large_gaps = [seg for seg in clips if seg.get("source") == "gap_fill" and seg_duration(seg) > 10.0]
    if large_gaps:
        print(f"\nWARNING: {len(large_gaps)} unlabelled gap(s) >10s were auto-preserved (review boundaries):")
        for seg in large_gaps:
            print(f"  GAP: {seg['start']:.2f}s - {seg['end']:.2f}s ({seg_duration(seg):.2f}s)")

    # Route clips cleanly without ever splitting them:
    #   <= max_len (179s) -> 9:16 Shorts
    #   >  max_len (179s) -> 16:9 Long Video
    short_clips = [seg for seg in clips if seg_duration(seg) <= args.max_len]
    long_clips = [seg for seg in clips if seg_duration(seg) > args.max_len]
    long_items = [(video, seg, audio_available) for seg in long_clips]

    print(f"\nDetected clips: {len(clips)} ({len(short_clips)} for 9:16 Shorts, {len(long_clips)} for 16:9 Long Video)")
    for index, seg in enumerate(clips, 1):
        bucket = "16:9 LONG" if seg_duration(seg) > args.max_len else "9:16 SHORT"
        extra = f" | [{seg['anime']}] {seg['title']}" if seg["anime"] or seg["title"] else ""
        print(f"Clip {index:03d} [{bucket}]: {seg['start']:.2f}s - {seg['end']:.2f}s ({seg_duration(seg):.2f}s){extra}")

    single_clip_mode = (used_gemini and not args.ai_combine) or args.one_clip_per_short
    if short_clips:
        if single_clip_mode:
            groups, final_short_clips, unused_clips, rescued = one_clip_per_short(short_clips)
        else:
            standalone_after = min(args.max_len, max(args.min_len, args.target_len))
            groups, final_short_clips, unused_clips, rescued = group_into_shorts(
                short_clips,
                args.min_len,
                args.target_len,
                args.max_len,
                standalone_after,
                strict_min_len=args.strict_min_len,
            )
    else:
        groups, final_short_clips, unused_clips, rescued = [], [], [], 0

    if not groups and not long_items:
        print("No usable clips were detected.")
        return used_live_api, []

    show_video_plan(
        groups, long_items, mode, len(final_short_clips), unused_clips, rescued, args, single_clip_mode
    )
    write_plan_metadata(
        args.output_dir, video, groups, long_items, mode, single_clip_mode, args.merge_long_batch
    )

    if args.dry_run:
        print("\nDry run enabled; skipping rendering.")
        return used_live_api, (long_items if args.merge_long_batch else [])

    render_long_here = bool(long_items) and not args.merge_long_batch
    if not groups and not render_long_here:
        return used_live_api, long_items

    short_destinations = [short_output_path(args.output_dir, video, i) for i in range(1, len(groups) + 1)]
    existing_shorts = [
        (not args.overwrite and is_valid_rendered_file(dest)) for dest in short_destinations
    ]
    pending_short_count = sum(1 for done in existing_shorts if not done)
    skipped_short_count = len(groups) - pending_short_count

    long_dest = long_output_path(args.output_dir, f"{video.stem}_long") if render_long_here else None
    long_already_done = (
        bool(render_long_here and long_dest is not None)
        and (not args.overwrite and is_valid_rendered_file(long_dest))
    )
    pending_long = render_long_here and not long_already_done

    if pending_short_count == 0 and not pending_long:
        print(f"\nAll outputs for {video.name} are already rendered; skipping (pass --overwrite to re-render).")
        return used_live_api, (long_items if args.merge_long_batch else [])

    if not args.yes:
        targets = []
        if pending_short_count:
            note = f" (skipping {skipped_short_count} already rendered)" if skipped_short_count else ""
            targets.append(f"{pending_short_count} Short(s){note}")
        if pending_long:
            targets.append("1 16:9 long video")
        elif render_long_here and long_already_done:
            targets.append("0 long video (already rendered)")
        answer = input(f"\nRender {' + '.join(targets)}? [y/N]: ").strip().lower()
        if answer not in ("y", "yes"):
            print("Rendering skipped.")
            return used_live_api, (long_items if args.merge_long_batch else [])

    # 1) Render 9:16 Shorts
    completed = skipped = failed = 0
    for index, (group, destination, already_done) in enumerate(
        zip(groups, short_destinations, existing_shorts), 1
    ):
        if already_done:
            skipped += 1
            print(f"\n[Short {index}/{len(groups)}] SKIP (already rendered): {destination.name}")
            continue
        temporary = destination.with_name(destination.stem + ".partial.mp4")
        print(f"\n[Short {index}/{len(groups)}] Rendering {destination.name}...")
        t0 = time.time()
        try:
            render_short(video, temporary, group, audio_available, args)
            if not temporary.exists() or temporary.stat().st_size == 0:
                raise RuntimeError("Output file is empty.")
            out_dur = get_duration(temporary)
            temporary.replace(destination)
            completed += 1
            print(f"SUCCESS: {destination.name} ({out_dur:.1f}s rendered in {time.time() - t0:.1f}s)")
        except Exception as exc:
            failed += 1
            print(f"FAILED: {exc}")
            if temporary.exists():
                temporary.unlink()

    # 2) Render per-video 16:9 Long Video (when not using --merge-long-batch)
    if render_long_here and long_dest is not None:
        if long_already_done:
            skipped += 1
            print(f"\n[16:9 Long Video] SKIP (already rendered): {long_dest.name}")
            chapters_path = long_dest.with_name(long_dest.stem + "_chapters.txt")
            if not chapters_path.exists():
                write_chapters_file(long_dest, build_chapters(long_items))
        else:
            temporary = long_dest.with_name(long_dest.stem + ".partial.mp4")
            print(f"\n[16:9 Long Video] Combining {len(long_items)} clip(s) -> {long_dest.name}...")
            t0 = time.time()
            try:
                render_long_video_16x9(temporary, long_items, args)
                if not temporary.exists() or temporary.stat().st_size == 0:
                    raise RuntimeError("Output file is empty.")
                out_dur = get_duration(temporary)
                temporary.replace(long_dest)
                write_chapters_file(long_dest, build_chapters(long_items))
                completed += 1
                print(f"SUCCESS: {long_dest.name} ({out_dur:.1f}s / {out_dur / 60:.2f} min rendered in {time.time() - t0:.1f}s)")
            except Exception as exc:
                failed += 1
                print(f"FAILED 16:9 long video: {exc}")
                if temporary.exists():
                    temporary.unlink()

    print(f"\nFinished {video.name}: {completed} rendered, {skipped} skipped, {failed} failed.")
    return used_live_api, (long_items if args.merge_long_batch else [])


def process_batch_long_videos(batch_long_items, args):
    """Combine all collected >max_len clips across the folder into 16:9 compilations."""
    if not batch_long_items:
        return
    chunks = chunk_long_batch_items(batch_long_items, args.long_max_min * 60.0)

    print("\n" + "=" * 68)
    print(f"BATCH 16:9 LONG VIDEO PLAN ({args.long_width}x{args.long_height})")
    print("=" * 68)
    batch_plan = []
    for idx, chunk in enumerate(chunks, 1):
        dur = sum(seg_duration(seg) for _, seg, _ in chunk)
        chapters = build_chapters(chunk)
        print(f"\nLong Video {idx:03d}: {dur:.1f}s ({dur / 60:.2f} min) | {len(chunk)} clip(s)")
        for ch in chapters:
            print(f"  {ch['timestamp']} {ch['label']} ({ch['duration_seconds']:.1f}s)")
        batch_plan.append({
            "long_video_index": idx,
            "expected_filename": f"long_videos/batch_long_{idx:03d}.mp4",
            "duration_seconds": round(dur, 2),
            "clip_count": len(chunk),
            "chapters": chapters,
        })

    long_dir = args.output_dir / "long_videos"
    long_dir.mkdir(parents=True, exist_ok=True)
    plan_path = long_dir / "batch_long_plan.json"
    plan_path.write_text(json.dumps({"long_videos": batch_plan}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBatch 16:9 plan saved: {plan_path}")

    if args.dry_run:
        print("Dry run enabled; skipping batch 16:9 rendering.")
        return

    destinations = [long_output_path(args.output_dir, f"batch_long_{i:03d}") for i in range(1, len(chunks) + 1)]
    existing_chunks = [
        (not args.overwrite and is_valid_rendered_file(dest)) for dest in destinations
    ]
    pending_count = sum(1 for done in existing_chunks if not done)
    skipped_count = len(chunks) - pending_count

    if pending_count == 0:
        print("\nAll batch 16:9 long videos are already rendered; skipping (pass --overwrite to re-render).")
        return

    if not args.yes:
        note = f" (skipping {skipped_count} already rendered)" if skipped_count else ""
        answer = input(f"\nRender {pending_count} batch 16:9 long video(s){note}? [y/N]: ").strip().lower()
        if answer not in ("y", "yes"):
            print("Batch 16:9 rendering skipped.")
            return

    completed = skipped = failed = 0
    for idx, (chunk, destination, already_done) in enumerate(
        zip(chunks, destinations, existing_chunks), 1
    ):
        if already_done:
            skipped += 1
            print(f"\n[Batch 16:9 {idx}/{len(chunks)}] SKIP (already rendered): {destination.name}")
            chapters_path = destination.with_name(destination.stem + "_chapters.txt")
            if not chapters_path.exists():
                write_chapters_file(destination, build_chapters(chunk))
            continue
        temporary = destination.with_name(destination.stem + ".partial.mp4")
        print(f"\n[Batch 16:9 {idx}/{len(chunks)}] Rendering {destination.name} ({len(chunk)} clip(s))...")
        t0 = time.time()
        try:
            render_long_video_16x9(temporary, chunk, args)
            if not temporary.exists() or temporary.stat().st_size == 0:
                raise RuntimeError("Output file is empty.")
            out_dur = get_duration(temporary)
            temporary.replace(destination)
            write_chapters_file(destination, build_chapters(chunk))
            completed += 1
            print(f"SUCCESS: {destination.name} ({out_dur:.1f}s / {out_dur / 60:.2f} min rendered in {time.time() - t0:.1f}s)")
        except Exception as exc:
            failed += 1
            print(f"FAILED: {exc}")
            if temporary.exists():
                temporary.unlink()
    print(f"\nBatch 16:9 completed: {completed} rendered, {skipped} skipped, {failed} failed.")


def parse_resolution(value):
    match = re.fullmatch(r"(\d+)\s*[xX]\s*(\d+)", value.strip())
    if not match:
        raise argparse.ArgumentTypeError("Resolution must be WIDTHxHEIGHT (e.g. 1920x1080 or 1280x720).")
    w, h = int(match.group(1)), int(match.group(2))
    if w < 320 or h < 180 or w % 2 != 0 or h % 2 != 0:
        raise argparse.ArgumentTypeError("Width and height must be even numbers >= 320x180.")
    return w, h


def resolve_model_chain(args):
    chain = []
    if args.model:
        chain.append(args.model.strip())
    for item in args.models.split(","):
        m = item.strip()
        if m and m not in chain:
            chain.append(m)
    if args.fallback_model:
        fm = args.fallback_model.strip()
        if fm and fm not in chain:
            chain.append(fm)
    return chain


def parse_args():
    parser = argparse.ArgumentParser(
        description="Funny Anime Moments Shorts (9:16) + Long-Video (16:9) Generator (v5.0)"
    )
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help="Input folder of source videos.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output folder for Shorts and long_videos/.")
    parser.add_argument("--video", type=Path, default=None, help="Process a single video file instead of input-dir.")
    parser.add_argument(
        "--skip-separators", "--ai-only", dest="skip_separators", action="store_true",
        help="Skip visual separator template scanning and go straight to Gemini AI.",
    )
    parser.add_argument("--api-keys", default=None, help="Comma-separated Gemini API keys (or set GEMINI_API_KEYS / GEMINI_API_KEY_1..N).")
    parser.add_argument("--api-keys-file", type=Path, default=None, help="Path to text file with one Gemini API key per line (# comments allowed).")
    parser.add_argument(
        "--key-strategy",
        choices=("best-model", "exhaust-key"),
        default="best-model",
        help="best-model: round-robin keys on top model first (default); exhaust-key: drain all models on Key #1 before Key #2.",
    )
    parser.add_argument("--min-len", type=float, default=MIN_SHORT_LEN, help="Min grouped Short duration (default: 60; ignored in 1-clip AI mode).")
    parser.add_argument("--target-len", type=float, default=TARGET_LEN, help="Target grouped Short duration (default: 120).")
    parser.add_argument("--max-len", type=float, default=MAX_SHORT_LEN, help="Shorts ceiling in seconds; clips longer than this go to 16:9 long video (default: 179).")
    parser.add_argument("--long-res", type=parse_resolution, default=(LONG_WIDTH, LONG_HEIGHT), help="16:9 long video resolution (default: 1920x1080; use 1280x720 for faster renders).")
    parser.add_argument("--merge-long-batch", action="store_true", help="Combine >max-len clips across ALL videos in the batch into 16:9 compilation(s).")
    parser.add_argument("--long-max-min", type=float, default=LONG_BATCH_MAX_MINUTES, help="Max length in minutes per batch 16:9 compilation with --merge-long-batch (default: 20).")
    parser.add_argument("--one-clip-per-short", action="store_true", help="Also force 1 clip per Short in visual-template mode.")
    parser.add_argument("--ai-combine", action="store_true", help="Combine multiple <=max-len AI clips into grouped Shorts instead of 1 clip per Short.")
    parser.add_argument("--strict-min-len", action="store_true", help="When combining clips, drop leftovers under --min-len instead of rescuing them.")
    parser.add_argument("--ocr", action="store_true", help="Enable optional countdown OCR (slower).")
    parser.add_argument("--ocr-workers", type=int, default=OCR_DEFAULT_WORKERS, help="Parallel Tesseract workers (default: 2).")
    parser.add_argument("--refresh-ai", action="store_true", help="Ignore cached Gemini response and re-analyze.")
    parser.add_argument("--no-proxy", action="store_true", help="Upload original video instead of compressed AI proxy.")
    parser.add_argument("--ai-delay", type=float, default=0.0, help="Cooldown seconds between live Gemini calls.")
    parser.add_argument("--models", default=AI_DEFAULT_MODELS, help=f"Comma-separated Gemini model fallback chain (default: {AI_DEFAULT_MODELS}).")
    parser.add_argument("--model", default=None, help="Optional primary model prepended to --models.")
    parser.add_argument("--fallback-model", default=None, help="Optional extra fallback model appended to --models.")
    parser.add_argument("--normalize-audio", action="store_true", help="Normalize loudness to YouTube -14 LUFS.")
    parser.add_argument("--fade-ms", type=float, default=AUDIO_FADE_MS, help="Edge audio micro-fade in ms (default: 15, 0=off).")
    parser.add_argument("--bg-brightness", type=float, default=BG_BRIGHTNESS, help="Blurred background brightness shift for 9:16 Shorts (default: -0.06).")
    parser.add_argument("--overwrite", action="store_true", help="Re-render outputs even if they already exist (default: skip already rendered).")
    parser.add_argument("-y", "--yes", action="store_true", help="Auto-render without confirmation prompt.")
    parser.add_argument("--dry-run", action="store_true", help="Generate plans and metadata JSON without rendering.")
    parser.add_argument("--add-template", nargs=2, metavar=("VIDEO", "SECONDS"), help="Extract a separator template at SECONDS.")
    parser.add_argument("--template-name", default=None, help="Optional name for a newly added template.")
    args = parser.parse_args()

    if not (5.0 <= args.min_len <= args.target_len <= args.max_len <= 180.0):
        parser.error("Duration bounds must satisfy: 5 <= min-len <= target-len <= max-len <= 180.")
    if args.ai_delay < 0:
        parser.error("--ai-delay must be non-negative.")
    if args.long_max_min < 3.0:
        parser.error("--long-max-min must be at least 3 minutes.")
    args.models = resolve_model_chain(args)
    if not args.models:
        parser.error("At least one Gemini model must be configured.")
    args.long_width, args.long_height = args.long_res
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


def main():
    args = parse_args()
    check_dependencies()

    if args.add_template:
        add_template(args.add_template[0], args.add_template[1], args.template_name)
        return

    templates = [] if args.skip_separators else get_templates()
    raw_keys, key_sources = load_api_keys(args)
    key_pool = KeyPool(raw_keys, args.models, strategy=args.key_strategy, sources=key_sources)

    if args.video is not None:
        video_path = args.video.expanduser()
        if not video_path.is_file():
            raise SystemExit(f"Video not found: {video_path}")
        videos = [video_path]
    else:
        in_dir = args.input_dir.expanduser()
        videos = sorted(
            [p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS],
            key=lambda p: p.name.lower(),
        ) if in_dir.exists() else []

    if not videos:
        print(f"No supported videos found in: {args.input_dir}")
        return

    print("\n" + "=" * 68)
    print("FUNNY ANIME SHORTS (9:16) + LONG VIDEO (16:9) GENERATOR (v5.0)")
    print("=" * 68)
    print(f"Videos found: {len(videos)}")
    if args.skip_separators:
        print("Separator check: SKIPPED (--skip-separators -> direct to Gemini AI)")
    else:
        print(f"Visual templates loaded: {len(templates)}")
    print(f"Output: {args.output_dir}")
    print(f"Existing outputs: {'OVERWRITE (--overwrite)' if args.overwrite else 'SKIP ALREADY RENDERED'}")
    print(f"Clips <= {args.max_len:.0f}s: 9:16 Shorts ({SHORT_WIDTH}x{SHORT_HEIGHT}, {'grouped' if args.ai_combine else '1 clip per Short'})")
    long_mode = (
        f"BATCH MERGED 16:9 ({args.long_width}x{args.long_height}, max {args.long_max_min:.0f} min/video)"
        if args.merge_long_batch
        else f"PER-VIDEO 16:9 ({args.long_width}x{args.long_height}, no splitting)"
    )
    print(f"Clips >  {args.max_len:.0f}s: {long_mode}")
    print(f"OCR: {'ENABLED (--ocr)' if args.ocr else 'DISABLED'}")
    if key_pool.keys:
        src_note = f" from {', '.join(key_sources)}" if key_sources else ""
        print(f"Gemini API keys: {len(key_pool.keys)} loaded{src_note} (strategy: {args.key_strategy})")
    else:
        print("Gemini API keys: NONE configured (only visual templates or cached plans will work)")
    print(f"Gemini chain: {' -> '.join(args.models)} (1 pass, no FFmpeg fallback)")
    if args.ai_delay > 0:
        print(f"AI cooldown between videos: {args.ai_delay:.0f}s")
    print(f"Audio normalize (-14 LUFS): {'ON' if args.normalize_audio else 'OFF'} | Edge fade: {args.fade_ms:.0f}ms")

    successful = failed = 0
    batch_long_items = []

    for idx, video in enumerate(videos):
        try:
            used_live_api, queued_long = process_video(video, templates, args, key_pool)
            batch_long_items.extend(queued_long)
            successful += 1
            if used_live_api and args.ai_delay > 0 and idx < len(videos) - 1:
                print(f"\nCooling down {args.ai_delay:.0f}s before next video...")
                time.sleep(args.ai_delay)
        except AllKeysExhaustedError as exc:
            failed += 1
            print(f"\nSKIPPED {video.name}: {exc}")
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            break
        except Exception as exc:
            failed += 1
            print(f"\nERROR processing {video.name}: {exc}")

    if args.merge_long_batch and batch_long_items:
        try:
            process_batch_long_videos(batch_long_items, args)
        except KeyboardInterrupt:
            print("\nBatch 16:9 rendering interrupted by user.")
        except Exception as exc:
            print(f"\nERROR rendering batch 16:9 long video: {exc}")

    key_pool.print_summary()

    print("\n" + "=" * 68)
    print("ALL PROCESSING COMPLETED")
    print("=" * 68)
    print(f"Videos completed: {successful}")
    print(f"Videos failed: {failed}")
    print(f"Shorts directory: {args.output_dir}")
    print(f"16:9 Long videos directory: {args.output_dir / 'long_videos'}")


if __name__ == "__main__":
    main()
