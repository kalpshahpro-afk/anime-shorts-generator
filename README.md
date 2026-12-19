FUNNY ANIME SHORTS (9:16) + LONG VIDEO (16:9) GENERATOR - v5.0 (TERMUX)
=======================================================================

CONTENTS
- shorts-v5.py: Termux-optimized Shorts (9:16) + Long-Video (16:9) generator
  with multi-API key pooling and automatic resume
- gemini_keys.txt: optional local file for Gemini API keys (auto-detected if
  no CLI/env keys are set; keep out of Git)
- separator_templates/: visual separator reference frames (.npy)
- .shorts_cache/: cached Gemini AI clip boundaries per video (compatible with
  existing v4.4 cache files)
- Results/<video>_short_XXX.mp4: rendered 9:16 Shorts (1080x1920)
- Results/<video>_plan.json: clip timestamps, anime names, titles, and chapters
- Results/long_videos/<video>_long.mp4: 16:9 video of all >179s clips from that video
- Results/long_videos/<video>_long_chapters.txt: ready-to-paste YouTube Chapters
- Results/long_videos/batch_long_XXX.mp4 (+ _chapters.txt, batch_long_plan.json):
  cross-video 16:9 compilations when --merge-long-batch is used

WHAT'S NEW IN v5.0
------------------
- Multi-API key pool: loads keys from --api-keys, --api-keys-file,
  GEMINI_API_KEYS, GEMINI_API_KEY_1..N, GEMINI_API_KEY, or gemini_keys.txt.
- Two rotation strategies (--key-strategy):
  * best-model (default): round-robins across keys on the top model first
    (gemini-helium) to spread RPM/TPM load, dropping to lower models only when
    all keys hit daily quota on the higher model.
  * exhaust-key: uses Key #1 across all models before switching to Key #2
    (minimizes File API uploads on slower mobile connections).
- Project-safe File API uploads: builds ai_proxy.mp4 once per video, uploads
  lazily per key only when needed, reuses that key's active upload across its
  models, and deletes all temporary uploads automatically on exit.
- Smart per-(key, model) tracking: skips daily-quota-exhausted (PerDay /
  retryDelay >= 120s) buckets immediately, disables invalid/unauthorized
  (401/403) keys for the rest of the run, masks keys in logs, and prints a
  per-key usage summary at the end of the batch.
- Full v4.4 cache compatibility: existing .shorts_cache/ files load without
  re-uploading or spending API quota.

PROCESSING ORDER
----------------
1. Fast Resume Check: Unless --overwrite, --dry-run, --refresh-ai, or
   --merge-long-batch is set, checks Results/<video>_plan.json and verifies all
   expected Shorts and per-video 16:9 outputs exist and pass ffprobe checks.
   Fully rendered videos are skipped immediately with zero scanning or API calls.
2. Visual Template Matching: Vectorized NumPy scan (10 FPS, 160x90, MAE <= 8.0)
   against separator_templates/*.npy. Near-black templates are blocked by both
   filename and pixel checks. Bypass completely with --skip-separators (--ai-only).
3. Manual & OCR Exclusions: Loads EXCLUDE_INTERVALS from the script, plus
   optional multithreaded Tesseract countdown detection when --ocr is passed.
4. Boundary Detection:
   - If visual template separators match, they define the clip boundaries.
   - Otherwise (or with --skip-separators), checks .shorts_cache/ for a valid
     cached Gemini result. If not cached (or --refresh-ai), builds a single
     ASCII-named 640px @ 5 FPS proxy (ai_proxy.mp4; disable with --no-proxy),
     uploads lazily per API key with auto-retry, and runs 1-pass Gemini
     exhaustive compilation-entry detection across the configured key/model pool
     (default chain: gemini-helium -> gemini-4-hydrogen -> gemini-3.8-flash).
   - No FFmpeg scene-cut fallback: if all keys/models fail or none are configured,
     the video reports the real error instead of producing bad scene cuts.
5. Interstitial Removal: Subtracts manual, OCR, and AI-identified non-anime
   interstitials (channel intros, subscribe outros, countdowns, sponsors).
6. Clean Routing (No Clip Splitting):
   - Clips <= --max-len (default 179s): routed to 9:16 Shorts (1080x1920).
     AI mode defaults to 1 clip per Short; visual-template mode defaults to
     grouped ~120s Shorts (pass --one-clip-per-short for 1 clip/Short there).
   - Clips >  --max-len (default 179s): kept completely intact and combined
     chronologically into 16:9 landscape video(s) (default 1920x1080) with
     auto-generated YouTube Chapters.
7. Mid-Video Resume & Rendering: Skips any individual Short or 16:9 file that
   already exists and passes ffprobe validation (pass --overwrite to rebuild).
   Uses fast per-segment input seeking, quarter-res blurred vertical background
   with subtle darkening, 15ms edge audio micro-fades, and optional -14 LUFS
   YouTube loudness normalization (--normalize-audio).

INSTALL ON TERMUX
-----------------
Required:
  pkg update
  pkg install python ffmpeg python-numpy
  pip install --upgrade google-genai

Optional OCR (only needed for --ocr):
  pkg install tesseract

API KEY SETUP (PICK ANY ONE)
----------------------------
Option 1 - Local key file (auto-detected if placed next to shorts-v5.py):
  cat << 'EOF' > gemini_keys.txt
  # One API key per line (# comments allowed)
  AIzaSy...KEY1
  AIzaSy...KEY2
  AIzaSy...KEY3
  EOF
  chmod 600 gemini_keys.txt

Option 2 - Comma-separated environment variable (add to ~/.bashrc):
  export GEMINI_API_KEYS="AIzaSy...KEY1,AIzaSy...KEY2,AIzaSy...KEY3"

Option 3 - Numbered or single environment variables:
  export GEMINI_API_KEY_1="AIzaSy...KEY1"
  export GEMINI_API_KEY_2="AIzaSy...KEY2"
  # or single key:
  export GEMINI_API_KEY="AIzaSy...KEY1"

Option 4 - CLI flags:
  python shorts-v5.py --api-keys "KEY1,KEY2" --skip-separators --dry-run
  python shorts-v5.py --api-keys-file ~/my_keys.txt --skip-separators --dry-run

Note: Gemini Free Tier quotas are tracked per Google Cloud project. Multiple
keys provide separate quota buckets only when created under separate projects.
Never commit gemini_keys.txt to Git.

RECOMMENDED WORKFLOW (LARGE BATCHES)
------------------------------------
Set Android Settings -> Apps -> Termux -> Battery -> Unrestricted, then run:

  termux-wake-lock

  # Step 1: Analyze & cache all videos first (no rendering yet).
  python shorts-v5.py --skip-separators --merge-long-batch --dry-run

  # Step 2: Render all Shorts + batch 16:9 long videos unattended from cache.
  # If interrupted mid-batch, re-run the exact same command to resume cleanly.
  python shorts-v5.py --skip-separators --merge-long-batch --normalize-audio -y

  termux-wake-unlock

  # Step 3 (Optional): Sort finished outputs into Ready/, Custom/, Long Videos/
  python organize_results.py --dry-run
  python organize_results.py

COMMON RUN COMMANDS
-------------------
Minimize uploads on slow mobile data (drain Key #1 before switching to Key #2):
  python shorts-v5.py --skip-separators --key-strategy exhaust-key --dry-run

Mixed folder (use visual templates when present, Gemini otherwise, 1 clip/Short):
  python shorts-v5.py --one-clip-per-short --normalize-audio

Custom model priority chain:
  python shorts-v5.py --skip-separators --models "gemini-helium,gemini-4-hydrogen" --dry-run

Faster 720p 16:9 long videos:
  python shorts-v5.py --skip-separators --long-res 1280x720 --normalize-audio

Process a single video file:
  python shorts-v5.py --video "/path/to/video.mp4" --skip-separators --normalize-audio

Force re-render of already-rendered outputs (e.g. after enabling --normalize-audio):
  python shorts-v5.py --skip-separators --normalize-audio --overwrite -y

Force fresh Gemini analysis (ignore cache):
  python shorts-v5.py --skip-separators --refresh-ai --dry-run

Add a new visual separator template:
  python shorts-v5.py --add-template "/path/to/video.mp4" 73.5 --template-name my_style

CLI OPTIONS
-----------
  --input-dir PATH       Input folder (default: ~/storage/downloads/YouTube/Edited)
  --output-dir PATH      Output folder (default: ~/storage/downloads/YouTube/Results)
  --video PATH           Process one specific video file instead of --input-dir
  --skip-separators      Skip visual separator scan and go directly to Gemini AI
  --ai-only              Alias for --skip-separators
  --api-keys KEYS        Comma-separated Gemini API keys
  --api-keys-file PATH   Text file with one Gemini API key per line (# comments ok)
  --key-strategy MODE    best-model (default) or exhaust-key
  --models LIST          Comma-separated Gemini model chain
                         (default: gemini-helium,gemini-4-hydrogen,gemini-3.8-flash)
  --model ID             Optional primary model prepended to --models
  --fallback-model ID    Optional extra fallback model appended to --models
  --min-len SEC          Min grouped Short length (default: 60; ignored in 1-clip mode)
  --target-len SEC       Target grouped Short length (default: 120)
  --max-len SEC          Shorts cap in seconds; >max-len goes to 16:9 video (default: 179)
  --long-res WxH         16:9 long video resolution (default: 1920x1080; e.g. 1280x720)
  --merge-long-batch     Combine >max-len clips across all videos into 16:9 compilations
  --long-max-min MIN     Max minutes per compilation with --merge-long-batch (default: 20)
  --one-clip-per-short   Force 1 clip per Short in visual-template mode too
  --ai-combine           Combine multiple <=max-len AI clips into grouped Shorts
  --strict-min-len       When combining clips, drop leftovers under --min-len
  --ocr                  Enable optional Tesseract countdown OCR (slower)
  --ocr-workers N        Parallel Tesseract workers (default: 2)
  --refresh-ai           Ignore cached Gemini boundaries and re-upload/analyze
  --no-proxy             Upload original video instead of compressed 640px proxy
  --ai-delay SEC         Cooldown seconds between live Gemini calls (default: 0)
  --normalize-audio      Normalize audio loudness to YouTube -14 LUFS
  --fade-ms MS           Edge audio micro-fade in ms (default: 15; 0 disables)
  --bg-brightness VAL    Blurred background brightness shift for 9:16 Shorts (default: -0.06)
  --overwrite            Re-render outputs even if valid rendered files already exist
  -y, --yes              Render automatically without confirmation prompt
  --dry-run              Generate plans, titles, and JSON metadata without rendering
  --add-template V SEC   Extract visual separator template from video V at SEC
  --template-name NAME   Optional name for --add-template

CONFIGURATION
-------------
Default folders and constants can be edited near the top of shorts-v5.py or
overridden with CLI flags.
Supported extensions: .mp4, .mkv, .mov, .m4v, .webm.

Known one-off interstitials can be excluded without OCR by editing:

  EXCLUDE_INTERVALS = {
      "my_video.mp4": [(496.92, 542.50)]
  }

DURATION, FRAMING, AND AUDIO
----------------------------
- Shorts ceiling: 179s (1-second safety buffer so H.264/AAC packet rounding never
  pushes a Short past YouTube's 180s limit).
- 9:16 Shorts (1080x1920): full landscape frame preserved via Lanczos scaling
  (no crop/stretch), centered over a subtly darkened blurred vertical fill.
- 16:9 Long Videos (1920x1080 default): full landscape frame scaled cleanly with
  Lanczos and letterboxed/pillarboxed only if aspect ratio differs.
- Audio: 15ms micro-fade at clip boundaries prevents splice clicks; optional
  --normalize-audio levels quiet dialogue vs. loud screams to -14 LUFS.

IMPORTANT NOTES & LIMITATIONS
-----------------------------
- Keep `termux-wake-lock` active during uploads and renders so Android does not
  abort network sockets ([Errno 103]) or pause FFmpeg when the screen locks.
- Avoid rendering in 2+ Termux tabs at the same time (FFmpeg already saturates
  phone CPU cores and parallel encodes risk overheating or Android killing Termux).
- Remove or move finished source videos out of Edited/ after clearing Results/
  so they are not re-rendered on your next batch.
- Resume skipping checks exact filenames (<stem>_short_XXX.mp4, <stem>_long.mp4).
  If you change flags affecting grouping or audio normalization, pass --overwrite.
- Gemini boundaries, anime names, and titles are AI estimates. Skim the --dry-run
  plan before rendering large batches and review auto-generated titles before
  uploading to YouTube.
