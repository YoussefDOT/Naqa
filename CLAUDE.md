# CLAUDE.md — Naqāʾ Music Removal Project

This document is the full context for **Claude Code** to continue this project.
Read it completely before making changes.

---

## 1. What this project is

**Naqāʾ** is a free service that removes background music from audio and video
files, leaving only the voice/vocals. The intended audience is Muslims who want
to remove music from videos (lectures, nasheeds, reels, etc.). The whole thing is
designed to be **free to run and free for users.**

It has two parts:

1. **The API** — a Python (FastAPI) backend that does the actual music removal,
   already deployed and working on Hugging Face Spaces.
2. **The website** (`index.html`) — a static front-end that uploads a file to the
   API, shows a progress bar, and lets the user download the cleaned audio.

---

## 2. Current status (what already works)

- ✅ The API is **live** at `https://yousseff64-music-remover.hf.space`
  - Hugging Face Space repo: `Yousseff64/music-remover`
  - Endpoints:
    - `GET /` → health check, returns JSON `{status, model, model_loaded}`
    - `POST /separate` → multipart form field **`file`** (audio OR video).
      Returns the **vocals-only audio** as a `.wav` download.
    - `GET /docs` → auto-generated interactive test page (FastAPI/Swagger).
  - CORS is open (`allow_origins=["*"]`) so any website can call it.
- ✅ Music removal **confirmed working** on both nasheeds and **spoken-word-over-music**
  (the key test — these models are trained on sung vocals but handle speech well).
- ✅ MP4 (and other video) upload works: the API extracts audio via ffmpeg first.
- ✅ The website (`index.html`) is built, styled, and wired to the live API.

---

## 3. How the API works (backend internals)

**Stack:** Python 3.11, FastAPI, `audio-separator` (wraps UVR MDX-Net ONNX models),
onnxruntime (CPU), ffmpeg. Deployed via Docker on Hugging Face Spaces (free CPU tier).

**The model:** `UVR-MDX-NET-Inst_HQ_3.onnx` (set via `MODEL_FILENAME` env var).
It splits a track into two stems — Vocals and Instrumental — and the API returns
the Vocals stem.

**Request flow in `app.py`:**
1. Save uploaded file to a temp dir.
2. If extension is video (`.mp4 .mov .webm .mkv .avi .m4v`), run
   `ffmpeg -i input -vn -acodec pcm_s16le -ar 44100 out.wav` to extract audio.
3. Lazily initialize the `Separator` on first request (so a slow model download
   doesn't crash startup), then call `separator.separate(path)`.
4. The library writes stem files and returns their **bare filenames**. The code
   searches multiple dirs (workdir, the separator's `output_dir`, `OUTPUT_DIR`,
   cwd) to resolve the real path — **this matters**, see Gotcha #2 below.
5. Pick the file whose name contains `vocal`, return it as `vocals.wav`.

**Key files (in the HF Space repo):**
- `app.py` — the FastAPI app (all logic above).
- `requirements.txt` — uses `audio-separator[cpu]` (the `[cpu]` extra is REQUIRED;
  it pulls in onnxruntime) and a CPU-only torch wheel.
- `Dockerfile` — installs `ffmpeg`, `libsndfile1`, and `build-essential`
  (the C compiler is REQUIRED to build the `diffq` dependency from source —
  see Gotcha #1). Serves uvicorn on port **7860** (HF requirement).
- `README.md` — has the HF Spaces config front matter (`sdk: docker`) at the top.

---

## 4. Gotchas already solved (do NOT regress these)

These cost real debugging time. Keep them intact.

1. **`diffq` needs a C compiler.** `audio-separator` depends on `diffq`, which has
   no prebuilt wheel and compiles from source. The Dockerfile MUST install
   `build-essential` and `python3-dev`, or the build fails with
   "Failed building wheel for diffq".

2. **Output files land in `output_dir`, not always the workdir.** `audio-separator`
   returns bare filenames; the actual files may be written to its configured
   `output_dir`. `app.py` searches several directories to find them. If you
   refactor the separate handler, preserve this multi-dir search or you'll get
   "Separator produced no readable files" even though separation succeeded.

3. **`[cpu]` extra is mandatory.** `pip install audio-separator` alone does NOT
   install onnxruntime. Must be `audio-separator[cpu]`.

4. **Don't load the model at startup eagerly in a way that crashes the server.**
   Model loads lazily on first request. The first `/separate` call after a cold
   start is slow (downloads the ~50MB model once); that is expected, not a bug.

5. **"Factory rebuild" on HF is a full reset, not a retry.** Slow requests are
   normal on free CPU; don't factory-rebuild to "retry" a request.

6. **Concurrency is handled by a lock + semaphore — do NOT remove them.** See
   section 4b below. Removing the lock reintroduces a file cross-contamination
   bug where simultaneous users get each other's audio.

---

## 4b. Concurrency model (how multiple requests are handled)

The single shared `Separator` object can only safely run ONE separation at a
time (it mutates shared state like `output_dir`). The API handles concurrent
requests with three failsafes in `app.py`, all verified under an 8-simultaneous
-request stress test:

1. **Serialization lock (`_separation_lock`, an `asyncio.Lock`).** Only one
   separation runs at a time; others QUEUE. This prevents the cross-contamination
   bug. The heavy work runs in a worker thread via `asyncio.to_thread` so the
   event loop isn't blocked while a job runs.
2. **Admission control (`_admission`, an `asyncio.Semaphore(MAX_WAITING)`).** If
   `MAX_WAITING` (default 4) requests are already waiting/in-flight, new requests
   are rejected immediately with **HTTP 503 "service is busy"** instead of piling
   up until the container runs out of memory and dies. The slot is released in a
   `finally:` block so slots are never leaked.
3. **Per-job timeout (`JOB_TIMEOUT`, default 600s).** A stuck or huge file is
   stopped with **HTTP 504** so it can't block the queue forever.

Temp dirs are cleaned up after each response via a Starlette `BackgroundTask`.

`GET /` reports `busy_slots` / `max_slots` so you can see live load.

**Tune via env vars** (HF Space → Settings → Variables): `MAX_WAITING`,
`JOB_TIMEOUT`. On free CPU the real throughput is ~1 job at a time regardless;
raising `MAX_WAITING` only lengthens the queue, it does NOT add parallelism. True
parallelism requires multiple replicas, a GPU, or the in-browser approach.

---

## 5. The website (`index.html`)

Single self-contained file (HTML + CSS + JS inline). No build step, no dependencies
except Google Fonts (Poppins + Amiri for Arabic).

**Design:** dark green background (`--bg:#0a1410`), green accent (`--green:#1db954`),
gold secondary (`--gold:#c9a86a`), Poppins font, Islamic geometric SVG background
pattern, 8-point star ornament, corner flourishes, Arabic name نَقَاء, Qur'anic
phrase in footer. All colors are CSS variables in `:root`.

**Behavior (vanilla JS, no framework):**
- Drag-and-drop or click to select a file.
- On "Remove Music": POSTs `file` to `API_URL` as multipart form data.
- Shows a progress bar with rotating messages. **NOTE:** the API does not stream
  real progress, so the bar is a *simulated* ease-to-95% curve that jumps to 100%
  when the real response arrives. The messages (uploading, extracting, separating,
  etc.) are timed to feel truthful to what the backend is doing.
- On success: creates an object URL from the returned blob and shows a download
  button (`<originalname>_clean.wav`).
- On error: reads the JSON `detail` field from the API and shows it.

**The API URL is set once** near the top of the `<script>`:
```js
const API_URL = "https://yousseff64-music-remover.hf.space/separate";
```
If the Space URL changes, update this one line.

---

## 6. Known limitations / honest constraints

- **Speed:** free HF CPU tier takes ~1–3 minutes per file (cold start adds ~30s).
  This is the main UX weakness. There is no way to get free + fast + server-side
  at once. Options to make it faster (in rough order): switch to a lighter model;
  use a paid HF GPU tier (turns minutes into seconds, costs money); or move
  inference into the user's browser via onnxruntime-web (free at scale, speed
  depends on the user's device).
- **Output is audio, not video.** Even when an MP4 is uploaded, the API currently
  returns the cleaned *audio* (`.wav`). It does NOT yet return the video with the
  music removed and the picture re-attached. See the roadmap below.
- **Model is tuned for sung vocals** but works well on speech. If a particular
  clip comes out poorly, trying a different UVR model (one-line `MODEL_FILENAME`
  change) is the first lever.

---

## 7. Roadmap / likely next tasks for Claude Code

In rough priority order. Confirm with the user before large changes.

1. **`POST /clean-video` endpoint (HIGH VALUE).** Accept an mp4, remove the music,
   and return the **full video with the cleaned audio re-attached** so users get a
   watchable music-free video, not a detached wav. Implementation: extract audio →
   run separation → re-mux with ffmpeg, e.g.
   `ffmpeg -i original.mp4 -i vocals.wav -map 0:v -map 1:a -c:v copy -shortest out.mp4`.
   This is probably what most users actually want.

2. **Host the website.** It's a static file — deploy free on GitHub Pages, Netlify,
   Cloudflare Pages, or even as a second HF Static Space. Then it's a real product.

3. **Output format options.** Let the user choose mp3 vs wav (mp3 is much smaller
   to download). Convert with ffmpeg before returning.

4. **Speed improvements.** Evaluate a lighter/faster UVR model; consider chunked
   processing; document the paid-GPU path; or prototype the in-browser
   (onnxruntime-web) version for zero-cost scaling.

5. **Robustness.** Add a max file-size limit, a request timeout, and clean up temp
   dirs after each request (a FastAPI BackgroundTask). Add basic rate limiting if
   the API gets public traffic.

6. **Progress accuracy.** If real progress matters, switch to a job-based pattern:
   `POST /separate` returns a job id, the client polls `GET /status/{id}`. More
   work, but enables a truthful progress bar.

---

## 8. How to test changes

- **API health:** open `https://yousseff64-music-remover.hf.space/` — expect
  `{"status":"ok",...}`.
- **API function:** open `.../docs`, expand `POST /separate`, "Try it out",
  upload a file, Execute, download the result. First run is slow (model download).
- **Website:** open `index.html` locally in a browser; it talks to the live API
  directly (CORS is open). Test with both an audio file and an mp4, and with a
  spoken-word-over-music clip (the most important real-world case).
- After editing `app.py`/`Dockerfile`/`requirements.txt`, re-upload to the HF
  Space Files tab (or push via git) and watch the build logs. The real error in a
  failed build is ABOVE the "cache miss" summary line.

---

## 9. Deployment reference

- **HF Space:** `https://huggingface.co/spaces/Yousseff64/music-remover`
  (Docker SDK, free CPU basic, public). Live app URL is the `*.hf.space` domain.
- To update the backend: replace files in the Space's **Files** tab and commit,
  or connect a git remote and push. Builds run automatically.
- Env vars (optional, set in Space **Settings → Variables**):
  `MODEL_FILENAME` (default `UVR-MDX-NET-Inst_HQ_3.onnx`),
  `MODEL_DIR` (default `/tmp/models`), `OUTPUT_DIR` (default `/tmp/output`).
