#!/usr/bin/env python3
"""Zero-copy organizer for YouTube/Results Shorts and 16:9 Long Videos (Termux).

Moves (os.rename, never copies) rendered videos from YouTube/Results/ into:
  - YouTube/Ready/        : Multi-clip Shorts (and untitled template Shorts) as
                            "Funny Anime Moments #23.mp4", "#24.mp4", ...
  - YouTube/Custom/       : Single-clip AI Shorts named by their AI title, plus
                            descriptions.json containing all plan descriptions.
  - YouTube/Long Videos/  : 16:9 long videos as "Funny Anime Compilations #1.mp4",
                            "#2.mp4", ... with matching _chapters.txt & metadata.

Usage:
  python organize_results.py --dry-run
  python organize_results.py
"""

import argparse
import json
import os
import re
from pathlib import Path

YOUTUBE_DIR = Path.home() / "storage/downloads/YouTube"
RESULTS_DIR = YOUTUBE_DIR / "Results"
LONG_SRC_DIR = RESULTS_DIR / "long_videos"

READY_DIR = YOUTUBE_DIR / "Ready"
CUSTOM_DIR = YOUTUBE_DIR / "Custom"
LONG_DST_DIR = YOUTUBE_DIR / "Long Videos"

INVALID_FS_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WHITESPACE_RE = re.compile(r"\s+")
GENERIC_TITLES = {"", "funny anime moments"}


def sanitize_filename(name, max_len=120):
    text = (name or "").replace(":", " -").replace("\n", " ").replace("\r", " ")
    text = INVALID_FS_CHARS.sub("", text)
    text = WHITESPACE_RE.sub(" ", text).strip(" .")
    if len(text) > max_len:
        text = text[:max_len].rstrip(" .")
    return text


def next_numbered_path(directory, prefix, start_num, reserved):
    n = start_num
    while True:
        candidate = directory / f"{prefix} #{n}.mp4"
        key = str(candidate).lower()
        if not candidate.exists() and key not in reserved:
            reserved.add(key)
            return candidate, n + 1
        n += 1


def unique_named_path(directory, base_name, reserved):
    candidate = directory / f"{base_name}.mp4"
    key = str(candidate).lower()
    if not candidate.exists() and key not in reserved:
        reserved.add(key)
        return candidate
    counter = 2
    while True:
        candidate = directory / f"{base_name} ({counter}).mp4"
        key = str(candidate).lower()
        if not candidate.exists() and key not in reserved:
            reserved.add(key)
            return candidate
        counter += 1


def extract_ai_title(short_entry):
    clips = short_entry.get("clips") or []
    clip_title = (clips[0].get("title") or "").strip() if clips else ""
    if clip_title:
        return clip_title
    suggested = (short_entry.get("suggested_title") or "").strip()
    if suggested.lower() not in GENERIC_TITLES:
        return suggested
    return ""


def load_existing_json_list(path):
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("shorts", "compilations", "videos"):
                if isinstance(data.get(key), list):
                    return data[key]
    except Exception:
        pass
    return []


def collect_long_metadata(plan_files):
    """Map source long .mp4 filename -> metadata dict (chapters, duration, etc.)."""
    meta_by_name = {}

    batch_plan_path = LONG_SRC_DIR / "batch_long_plan.json"
    if batch_plan_path.is_file():
        try:
            data = json.loads(batch_plan_path.read_text(encoding="utf-8"))
            for item in data.get("long_videos") or []:
                fname = Path(item.get("expected_filename") or "").name
                if fname:
                    meta_by_name[fname] = item
        except Exception as exc:
            print(f"WARNING: could not read {batch_plan_path.name}: {exc}")

    for plan_path in plan_files:
        try:
            data = json.loads(plan_path.read_text(encoding="utf-8"))
            long_sec = data.get("long_video_16x9")
            if isinstance(long_sec, dict) and long_sec.get("expected_filename"):
                fname = Path(long_sec["expected_filename"]).name
                meta_by_name[fname] = long_sec
        except Exception:
            pass

    return meta_by_name


def verify_same_filesystem(src_dir, dst_dirs):
    src_dev = os.stat(src_dir).st_dev
    for d in dst_dirs:
        if os.stat(d).st_dev != src_dev:
            raise RuntimeError(
                f"Destination {d} is on a different filesystem than {src_dir}. "
                "Aborting to prevent copying files."
            )


def safe_rename(src, dst):
    if dst.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {dst}")
    os.rename(src, dst)


def main():
    parser = argparse.ArgumentParser(description="Zero-copy organizer for YouTube/Results")
    parser.add_argument("--ready-start", type=int, default=23, help="Starting # for Ready/ multi-clip Shorts (default: 23)")
    parser.add_argument("--long-start", type=int, default=1, help="Starting # for Long Videos/ compilations (default: 1)")
    parser.add_argument("--untitled-to-custom", action="store_true", help="Put single-clip template Shorts without AI titles in Custom/ instead of Ready/")
    parser.add_argument("--dry-run", action="store_true", help="Preview all moves without touching any files")
    parser.add_argument("--verbose", action="store_true", help="Print every single planned file move")
    parser.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt")
    args = parser.parse_args()

    if not RESULTS_DIR.is_dir():
        raise SystemExit(f"Results folder not found: {RESULTS_DIR}")

    plan_files = sorted(RESULTS_DIR.glob("*_plan.json"), key=lambda p: p.name.lower())
    if not plan_files:
        print(f"No *_plan.json files found in {RESULTS_DIR}")

    ready_moves = []   # (src, dst, reason)
    custom_moves = []  # (src, dst, metadata_entry)
    long_moves = []    # (src_mp4, dst_mp4, src_chap_or_None, dst_chap_or_None, metadata_entry)

    reserved_ready = set()
    reserved_custom = set()
    reserved_long = set()
    claimed_short_files = set()

    ready_num = args.ready_start
    long_num = args.long_start
    missing_from_plan = 0

    # 1) Plan Short moves from all *_plan.json files
    for plan_path in plan_files:
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"WARNING: skipping unreadable plan {plan_path.name}: {exc}")
            continue

        source_video = plan.get("source_video", plan_path.stem.removesuffix("_plan"))
        for short in plan.get("shorts") or []:
            expected = short.get("expected_filename")
            if not expected:
                continue
            src = RESULTS_DIR / expected
            if not src.is_file():
                missing_from_plan += 1
                continue

            claimed_short_files.add(src.name)
            clips = short.get("clips") or []
            clip_count = len(clips)
            ai_title = extract_ai_title(short)

            is_multi_clip = clip_count >= 2
            route_to_ready = is_multi_clip or (not ai_title and not args.untitled_to_custom)

            if route_to_ready:
                dst, ready_num = next_numbered_path(
                    READY_DIR, "Funny Anime Moments", ready_num, reserved_ready
                )
                reason = f"{clip_count} clips" if is_multi_clip else "1 clip (no AI title)"
                ready_moves.append((src, dst, reason))
            else:
                raw_title = ai_title or src.stem
                clean_name = sanitize_filename(raw_title) or sanitize_filename(src.stem) or src.stem
                dst = unique_named_path(CUSTOM_DIR, clean_name, reserved_custom)

                clip = clips[0] if clips else {}
                animes = short.get("animes") or ([clip["anime"]] if clip.get("anime") else [])
                meta_entry = {
                    "filename": dst.name,
                    "title": raw_title,
                    "anime": clip.get("anime") or (", ".join(animes) if animes else ""),
                    "animes": animes,
                    "description": (clip.get("description") or "").strip(),
                    "duration_seconds": short.get("duration_seconds"),
                    "source_video": source_video,
                    "original_filename": src.name,
                    "source_start": clip.get("start"),
                    "source_end": clip.get("end"),
                }
                custom_moves.append((src, dst, meta_entry))

    # 2) Check for any leftover .mp4 files in Results/ not listed in a plan JSON
    orphan_shorts = sorted(
        p for p in RESULTS_DIR.glob("*.mp4")
        if not p.name.endswith(".partial.mp4") and p.name not in claimed_short_files
    )

    # 3) Plan 16:9 Long Video moves
    long_meta_map = collect_long_metadata(plan_files)
    if LONG_SRC_DIR.is_dir():
        long_mp4s = sorted(
            (p for p in LONG_SRC_DIR.glob("*.mp4") if not p.name.endswith(".partial.mp4")),
            key=lambda p: p.name.lower(),
        )
        for src_mp4 in long_mp4s:
            dst_mp4, long_num = next_numbered_path(
                LONG_DST_DIR, "Funny Anime Compilations", long_num, reserved_long
            )
            src_chap = src_mp4.with_name(src_mp4.stem + "_chapters.txt")
            if src_chap.is_file():
                dst_chap = dst_mp4.with_name(dst_mp4.stem + "_chapters.txt")
            else:
                src_chap = dst_chap = None

            meta = long_meta_map.get(src_mp4.name, {})
            meta_entry = {
                "filename": dst_mp4.name,
                "chapters_file": dst_chap.name if dst_chap else None,
                "original_filename": src_mp4.name,
                "duration_seconds": meta.get("duration_seconds") or meta.get("total_duration_seconds"),
                "clip_count": meta.get("clip_count"),
                "chapters": meta.get("chapters", []),
            }
            long_moves.append((src_mp4, dst_mp4, src_chap, dst_chap, meta_entry))

    # Print summary
    print("=" * 68)
    print("ORGANIZE PLAN (ZERO-COPY os.rename MOVE)")
    print("=" * 68)
    multi_count = sum(1 for _, _, r in ready_moves if not r.startswith("1 clip"))
    untitled_count = len(ready_moves) - multi_count
    print(f"1) Ready/ ({READY_DIR}): {len(ready_moves)} video(s)")
    if ready_moves:
        print(f"   - {multi_count} multi-clip Short(s), {untitled_count} untitled template 1-clip Short(s)")
        print(f"   - Range: {ready_moves[0][1].name} -> {ready_moves[-1][1].name}")

    print(f"2) Custom/ ({CUSTOM_DIR}): {len(custom_moves)} single-clip AI Short(s)")
    if custom_moves:
        print(f"   - Descriptions JSON: {CUSTOM_DIR / 'descriptions.json'}")

    print(f"3) Long Videos/ ({LONG_DST_DIR}): {len(long_moves)} 16:9 compilation(s)")
    if long_moves:
        print(f"   - Range: {long_moves[0][1].name} -> {long_moves[-1][1].name}")

    if missing_from_plan:
        print(f"Note: {missing_from_plan} planned Short(s) were not found in Results/ (already moved or unrendered).")
    if orphan_shorts:
        print(f"Note: {len(orphan_shorts)} .mp4 file(s) in Results/ had no matching plan entry and will NOT be touched:")
        for p in orphan_shorts[:10]:
            print(f"   - {p.name}")

    if args.verbose or args.dry_run:
        if ready_moves:
            print("\n--- Ready/ moves ---")
            for src, dst, reason in ready_moves:
                print(f"  {src.name}  ->  {dst.name}  [{reason}]")
        if custom_moves:
            print("\n--- Custom/ moves ---")
            preview = custom_moves if args.verbose else custom_moves[:15]
            for src, dst, _ in preview:
                print(f"  {src.name}  ->  {dst.name}")
            if not args.verbose and len(custom_moves) > 15:
                print(f"  ... and {len(custom_moves) - 15} more (pass --verbose to list all)")
        if long_moves:
            print("\n--- Long Videos/ moves ---")
            for src, dst, src_c, dst_c, _ in long_moves:
                chap_note = f" (+ {dst_c.name})" if dst_c else ""
                print(f"  {src.name}  ->  {dst.name}{chap_note}")

    if not ready_moves and not custom_moves and not long_moves:
        print("\nNothing to move.")
        return

    if args.dry_run:
        print("\nDry run complete; no files were moved.")
        return

    if not args.yes:
        total = len(ready_moves) + len(custom_moves) + len(long_moves)
        ans = input(f"\nMove {total} video(s) now (zero-copy rename)? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Cancelled.")
            return

    # Create target directories and strictly verify same filesystem before moving anything.
    for d in (READY_DIR, CUSTOM_DIR, LONG_DST_DIR):
        d.mkdir(parents=True, exist_ok=True)
    verify_same_filesystem(RESULTS_DIR, (READY_DIR, CUSTOM_DIR, LONG_DST_DIR))

    moved_ready = moved_custom = moved_long = 0

    for src, dst, _ in ready_moves:
        safe_rename(src, dst)
        moved_ready += 1

    custom_json_path = CUSTOM_DIR / "descriptions.json"
    existing_custom_entries = load_existing_json_list(custom_json_path)
    new_custom_entries = []
    for src, dst, meta in custom_moves:
        safe_rename(src, dst)
        new_custom_entries.append(meta)
        moved_custom += 1

    if new_custom_entries:
        combined_custom = existing_custom_entries + new_custom_entries
        custom_json_path.write_text(
            json.dumps(
                {"total_shorts": len(combined_custom), "shorts": combined_custom},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    long_json_path = LONG_DST_DIR / "compilations.json"
    existing_long_entries = load_existing_json_list(long_json_path)
    new_long_entries = []
    for src_mp4, dst_mp4, src_chap, dst_chap, meta in long_moves:
        safe_rename(src_mp4, dst_mp4)
        if src_chap and dst_chap and src_chap.is_file():
            safe_rename(src_chap, dst_chap)
        new_long_entries.append(meta)
        moved_long += 1

    if new_long_entries:
        combined_long = existing_long_entries + new_long_entries
        long_json_path.write_text(
            json.dumps(
                {"total_compilations": len(combined_long), "compilations": combined_long},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    print("\n" + "=" * 68)
    print("DONE (ALL MOVES WERE ZERO-COPY RENAMES)")
    print("=" * 68)
    print(f"Moved to Ready/       : {moved_ready}")
    print(f"Moved to Custom/      : {moved_custom} (descriptions -> {custom_json_path})")
    print(f"Moved to Long Videos/ : {moved_long} (metadata -> {long_json_path})")


if __name__ == "__main__":
    main()
