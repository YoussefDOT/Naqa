"""
Music Removal API
-----------------
POST /separate  with a file (audio OR video) -> returns vocals-only WAV.
POST /youtube   with JSON {"url": ...}      -> returns a ZIP containing the
                vocals-only WAV + the original video with its audio replaced.

- Accepts audio (mp3/wav/m4a/flac...) or video (mp4/mov/webm...).
- If a video is sent, the audio track is extracted with ffmpeg first.
- Uses UVR MDX-Net (ONNX) via the `audio-separator` package to split
  the track into Vocals + Instrumental, and returns ONLY the vocals.
- For local video uploads, re-muxing is handled client-side by the website
  (FFmpeg.wasm). For YouTube links the video never reaches the browser, so
  this server downloads it with yt-dlp and does the re-mux itself.
"""

import os
import re
import shutil
import asyncio
import tempfile
import logging
import traceback
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.background import BackgroundTask
from audio_separator.separator import Separator

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("music-remover")

# ---- Config ---------------------------------------------------------------
MODEL_FILENAME = os.environ.get("MODEL_FILENAME", "UVR-MDX-NET-Inst_HQ_3.onnx")
MODEL_DIR = os.environ.get("MODEL_DIR", "/tmp/models")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/tmp/output")

# Concurrency controls (override via env vars if you move to bigger hardware):
#  - MAX_WAITING: how many requests may be queued/in-flight before we start
#    rejecting new ones with a friendly "busy" message instead of piling up
#    until the server runs out of memory and dies.
#  - JOB_TIMEOUT: hard cap (seconds) on a single separation, so one giant or
#    stuck file can't block the queue forever.
MAX_WAITING = int(os.environ.get("MAX_WAITING", "4"))
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT", "600"))  # 10 minutes

# YouTube limits: cap clip length and download time so one long video can't
# monopolize the free CPU. Quality is capped at 720p to keep files small.
MAX_YT_DURATION = int(os.environ.get("MAX_YT_DURATION", "1200"))  # 20 minutes
YT_TIMEOUT = int(os.environ.get("YT_TIMEOUT", "300"))  # 5 minutes to download

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(title="Music Removal API", version="1.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

# The separator is created lazily on the first request, so a slow/failed
# model download can't crash the whole server at startup.
_separator = None

# --- Concurrency failsafes -------------------------------------------------
# One shared separator object can only safely run ONE separation at a time
# (it mutates shared state like output_dir). This lock serializes the heavy
# step so concurrent requests QUEUE instead of colliding / corrupting outputs.
_separation_lock = asyncio.Lock()
# Admission control: cap how many requests can be waiting at once. Beyond this
# we reject fast with 503 rather than letting the queue grow until OOM.
_admission = asyncio.Semaphore(MAX_WAITING)


def get_separator() -> Separator:
    global _separator
    if _separator is None:
        log.info("Initializing separator and loading model %s ...", MODEL_FILENAME)
        s = Separator(output_dir=OUTPUT_DIR, model_file_dir=MODEL_DIR)
        s.load_model(model_filename=MODEL_FILENAME)
        _separator = s
        log.info("Model loaded.")
    return _separator


@app.get("/")
def health():
    # _admission._value is how many free slots remain; derive how many are busy.
    in_use = MAX_WAITING - _admission._value
    return {
        "status": "ok",
        "model": MODEL_FILENAME,
        "model_loaded": _separator is not None,
        "busy_slots": in_use,
        "max_slots": MAX_WAITING,
    }


def _extract_audio_if_video(in_path: Path) -> Path:
    if in_path.suffix.lower() in VIDEO_EXTS:
        wav_path = in_path.with_suffix(".extracted.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(in_path), "-vn",
             "-acodec", "pcm_s16le", "-ar", "44100", str(wav_path)],
            check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return wav_path
    return in_path



def _mux_vocals_into_video(original_video: Path, vocals_wav: Path, workdir: Path) -> Path:
    """Copy the video stream from original_video and replace its audio with vocals_wav."""
    out_path = workdir / "clean_video.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(original_video),
            "-i", str(vocals_wav),
            "-map", "0:v:0",   # video stream from original
            "-map", "1:a:0",   # audio from vocals
            "-c:v", "copy",    # no re-encode of video
            "-c:a", "aac",     # AAC is universally compatible in MP4
            "-b:a", "192k",
            "-shortest",
            str(out_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out_path


def _safe_name(s: str) -> str:
    """Keep letters/digits (any script), spaces, dashes; cap length for zip entry names."""
    s = re.sub(r"[^\w\- ]+", "", s, flags=re.UNICODE).strip()[:60]
    return s or "naqa"


def _resolve_cookiefile(workdir: Path) -> str | None:
    """
    Find YouTube cookies, if the operator supplied any. Two safe sources:

    1. YT_COOKIES_TXT  — the FULL TEXT of a Netscape cookies.txt, stored as an
       HF *Secret* (Settings -> Variables and secrets -> New secret). Secrets are
       NOT committed to the public repo, so your YouTube login stays private.
       We write it to a temp file at request time.
    2. YT_COOKIES_FILE — path to a cookies file already present on disk.

    Returns a file path, or None if no cookies were configured.
    """
    raw = os.environ.get("YT_COOKIES_TXT")
    if raw and raw.strip():
        p = workdir / "cookies.txt"
        p.write_text(raw)
        return str(p)
    path = os.environ.get("YT_COOKIES_FILE")
    if path and Path(path).exists():
        return path
    return None


def _download_youtube(url: str, workdir: Path) -> tuple[Path, str]:
    """Download a YouTube video as mp4 (<=720p). Returns (video_path, title)."""
    import yt_dlp

    opts = {
        # Looser format selector (no hard ext=mp4) so it works across the
        # different "player clients" below; merge_output_format forces mp4 out.
        "format": "bv*[height<=720]+ba/b[height<=720]/b",
        "outtmpl": str(workdir / "source.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        # FREE anti-bot trick: pretend to be YouTube's iOS / Android / TV apps.
        # The default "web" client is the one most often hit with the
        # "confirm you're not a bot" wall on datacenter IPs; the app clients
        # frequently slip past it. yt-dlp uses whichever responds.
        "extractor_args": {
            "youtube": {"player_client": ["ios", "android", "tv", "web"]}
        },
    }
    cookiefile = _resolve_cookiefile(workdir)
    if cookiefile:
        opts["cookiefile"] = cookiefile

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            duration = info.get("duration") or 0
            if duration > MAX_YT_DURATION:
                raise HTTPException(
                    400,
                    f"That video is too long ({duration // 60} min). "
                    f"The limit is {MAX_YT_DURATION // 60} minutes.",
                )
            info = ydl.extract_info(url, download=True)
            title = info.get("title") or "youtube"
    except HTTPException:
        raise
    except yt_dlp.utils.DownloadError as e:
        msg = str(e)
        log.error("yt-dlp failed: %s", msg)
        low = msg.lower()
        # Detect the bot wall specifically so the message is actionable.
        if ("sign in" in low or "not a bot" in low or "confirm you" in low
                or "cookies" in low):
            raise HTTPException(
                429,
                "YouTube is blocking this server with a bot check. "
                "The fix is to add YouTube cookies (YT_COOKIES_TXT secret).",
            )
        # Otherwise surface the tail of the real error so it can be diagnosed.
        raise HTTPException(
            400,
            "Could not fetch that YouTube video. Reason: " + msg[-300:],
        )

    video_path = next(
        (p for p in sorted(workdir.glob("source.*"))
         if p.suffix.lower() in VIDEO_EXTS),
        None,
    )
    if video_path is None:
        raise HTTPException(500, "YouTube download produced no video file.")
    return video_path, title


def _run_separation(workdir: Path, audio_path: Path) -> Path:
    """The heavy, blocking work. Runs inside a worker thread, under the lock."""
    sep = get_separator()
    sep.output_dir = str(workdir)
    outputs = sep.separate(str(audio_path))
    log.info("Separator returned: %s", outputs)

    # Resolve each returned name to an absolute path that exists.
    search_dirs = [workdir, Path(sep.output_dir), Path(OUTPUT_DIR), Path.cwd()]
    resolved = []
    for name in outputs:
        p = Path(name)
        if p.is_absolute() and p.exists():
            resolved.append(p)
            continue
        for d in search_dirs:
            cand = d / Path(name).name
            if cand.exists():
                resolved.append(cand)
                break
    log.info("Resolved existing files: %s", resolved)

    if not resolved:
        raise RuntimeError(f"Separator produced no readable files. Raw output: {outputs}")

    vocals_path = next((p for p in resolved if "vocal" in p.name.lower()), None)
    if vocals_path is None:
        raise RuntimeError(f"No vocals stem among outputs: {[p.name for p in resolved]}")
    return vocals_path


@app.post("/separate")
async def separate(file: UploadFile = File(...)):
    # --- Failsafe 1: admission control. If too many requests are already
    #     waiting, reject immediately with 503 instead of piling up until the
    #     container runs out of memory and the whole server dies.
    if _admission.locked() or _admission._value == 0:
        raise HTTPException(
            503,
            "The service is busy right now. Please try again in a minute.",
        )

    await _admission.acquire()
    workdir = Path(tempfile.mkdtemp())

    def _cleanup():
        shutil.rmtree(workdir, ignore_errors=True)

    try:
        # 1. Save upload.
        in_path = workdir / (file.filename or "input.wav")
        with open(in_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        log.info("Saved upload: %s (%d bytes)", in_path, in_path.stat().st_size)

        # 2. Extract audio if it's a video.
        audio_path = _extract_audio_if_video(in_path)

        # 3. --- Failsafe 2: serialize the heavy step with a lock so concurrent
        #        requests QUEUE instead of corrupting each other's output, and
        #    --- Failsafe 3: cap each job with a timeout so one stuck/huge file
        #        can't block the queue forever. The blocking work runs in a
        #        worker thread so it doesn't freeze the server's event loop.
        async with _separation_lock:
            log.info("Lock acquired, starting separation for %s", in_path.name)
            try:
                vocals_path = await asyncio.wait_for(
                    asyncio.to_thread(_run_separation, workdir, audio_path),
                    timeout=JOB_TIMEOUT,
                )
            except asyncio.TimeoutError:
                raise HTTPException(
                    504,
                    f"Processing took too long (over {JOB_TIMEOUT}s) and was stopped. "
                    f"Try a shorter file.",
                )

        # 4. Return the vocals file; clean up temp dir after it's sent.
        return FileResponse(
            path=str(vocals_path),
            media_type="audio/wav",
            filename=f"{in_path.stem}_clean.wav",
            background=BackgroundTask(_cleanup),
        )

    except HTTPException:
        _cleanup()
        raise
    except subprocess.CalledProcessError:
        _cleanup()
        raise HTTPException(400, "Could not read that file (bad/unsupported format).")
    except Exception as e:
        _cleanup()
        tb = traceback.format_exc()
        log.error("Processing failed:\n%s", tb)
        raise HTTPException(500, f"Processing failed: {type(e).__name__}: {e}")
    finally:
        # Always free the admission slot, even on error, so the server never
        # "leaks" slots and wedges itself into a permanently-busy state.
        _admission.release()


class YouTubeRequest(BaseModel):
    url: str


_YT_HOSTS = {"youtube.com", "youtu.be", "music.youtube.com"}


@app.post("/youtube")
async def youtube(req: YouTubeRequest):
    # Strict host allowlist — this endpoint must not become a generic
    # "make my server download any URL" proxy (SSRF).
    host = (urlparse(req.url).hostname or "").lower()
    host = host.removeprefix("www.").removeprefix("m.")
    if host not in _YT_HOSTS:
        raise HTTPException(400, "Only YouTube links are supported.")

    if _admission.locked() or _admission._value == 0:
        raise HTTPException(
            503,
            "The service is busy right now. Please try again in a minute.",
        )

    await _admission.acquire()
    workdir = Path(tempfile.mkdtemp())

    def _cleanup():
        shutil.rmtree(workdir, ignore_errors=True)

    try:
        # 1. Download the video (off the event loop, with its own timeout).
        try:
            video_path, title = await asyncio.wait_for(
                asyncio.to_thread(_download_youtube, req.url, workdir),
                timeout=YT_TIMEOUT,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                504,
                f"Downloading from YouTube took too long (over {YT_TIMEOUT}s). "
                f"Try a shorter video.",
            )

        # 2. Extract the audio track.
        audio_path = _extract_audio_if_video(video_path)

        # 3. Separate vocals — same lock + timeout failsafes as /separate.
        async with _separation_lock:
            log.info("Lock acquired, separating YouTube clip: %s", title)
            try:
                vocals_path = await asyncio.wait_for(
                    asyncio.to_thread(_run_separation, workdir, audio_path),
                    timeout=JOB_TIMEOUT,
                )
            except asyncio.TimeoutError:
                raise HTTPException(
                    504,
                    f"Processing took too long (over {JOB_TIMEOUT}s) and was "
                    f"stopped. Try a shorter video.",
                )

        # 4. Re-mux: original video picture + clean vocals audio.
        clean_video = await asyncio.to_thread(
            _mux_vocals_into_video, video_path, vocals_path, workdir
        )

        # 5. Bundle both results into one ZIP and send it.
        safe = _safe_name(title)
        zip_path = workdir / "result.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(vocals_path, arcname=f"{safe}_vocals.wav")
            zf.write(clean_video, arcname=f"{safe}_clean.mp4")

        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename="naqa_youtube.zip",
            background=BackgroundTask(_cleanup),
        )

    except HTTPException:
        _cleanup()
        raise
    except subprocess.CalledProcessError:
        _cleanup()
        raise HTTPException(400, "Could not process that video (bad/unsupported format).")
    except Exception as e:
        _cleanup()
        tb = traceback.format_exc()
        log.error("YouTube processing failed:\n%s", tb)
        raise HTTPException(500, f"Processing failed: {type(e).__name__}: {e}")
    finally:
        _admission.release()
