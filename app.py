"""
Instagram Reels transcriber.

Pipeline per request: yt-dlp downloads the reel -> ffmpeg extracts audio ->
OpenAI Whisper (whisper-1) transcribes it -> an OpenAI chat model cleans up
the transcript per the content rules below. Every attempt is logged to a
Supabase (Postgres) database.
"""

import hmac
import json
import os
import subprocess
import tempfile
import traceback
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv
from flask import Flask, Response, g, jsonify, render_template, request, stream_with_context
from openai import OpenAI
import yt_dlp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))
DATABASE_URL = os.environ.get("DATABASE_URL")
CLEAN_MODEL = os.environ.get("OPENAI_CLEAN_MODEL", "gpt-5.4")
HISTORY_LIMIT = 20
APP_USERNAME = os.environ.get("APP_USERNAME")
APP_PASSWORD = os.environ.get("APP_PASSWORD")

app = Flask(__name__)


@app.before_request
def require_login():
    """Gate the whole app behind one shared Basic Auth login, if configured."""
    if not APP_USERNAME or not APP_PASSWORD:
        return None
    auth = request.authorization
    valid = (
        auth is not None
        and hmac.compare_digest(auth.username or "", APP_USERNAME)
        and hmac.compare_digest(auth.password or "", APP_PASSWORD)
    )
    if not valid:
        return Response(
            "Authentication required.",
            401,
            {"WWW-Authenticate": 'Basic realm="Beli Reel Transcriber"'},
        )
    return None

CLEANUP_SYSTEM_PROMPT = """You clean up raw speech-to-text transcripts of Instagram Reels for the Beli app. Apply ONLY these rules, in order:

1. Standardize "Belly" or "Belli" (any casing) to "Beli" - this is the app's name.
2. Correct phonetically garbled restaurant and dish names. First identify the city or neighborhood the transcript is set in (stated directly, or implied by other venues, landmarks, or context mentioned). Use that location together with your knowledge of real restaurants, bars, and dishes there to resolve the correct name with confidence before falling back to a literal guess.
3. If, even after considering the city context, you still cannot determine a real, correct name, use your best-effort standard spelling of what was phonetically said. Never mark uncertainty in the output - no "[?]", no brackets, no notes, no hedging of any kind. The correction rules above are a best-effort process; the final transcript text must always read as a clean, finished transcript.
4. Fix obvious punctuation and capitalization mistakes that are artifacts of raw speech-to-text (sentence casing, missing periods/commas, etc).

This is a cleanup pass, not a rewrite. Preserve the original phrasing, tone, filler words, and word choice in every other respect. Do not summarize, do not add commentary or notes, and do not explain your edits. Return ONLY the cleaned transcript text and nothing else."""


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------

def init_db():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL environment variable is not set")
    conn = psycopg2.connect(DATABASE_URL)
    with conn, conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS transcriptions (
                id SERIAL PRIMARY KEY,
                url TEXT NOT NULL,
                raw_text TEXT,
                cleaned_text TEXT,
                status TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
    conn.close()


def get_db():
    db = getattr(g, "_db", None)
    if db is None:
        db = g._db = psycopg2.connect(DATABASE_URL, cursor_factory=psycopg2.extras.RealDictCursor)
    return db


@app.teardown_appcontext
def close_db(_exception=None):
    db = getattr(g, "_db", None)
    if db is not None:
        db.close()


def save_attempt(url, raw_text, cleaned_text, status, error):
    db = get_db()
    with db, db.cursor() as cur:
        cur.execute(
            """
            INSERT INTO transcriptions (url, raw_text, cleaned_text, status, error, created_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (url, raw_text, cleaned_text, status, error, datetime.now(timezone.utc).isoformat()),
        )


def get_history(limit=HISTORY_LIMIT):
    db = get_db()
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, url, raw_text, cleaned_text, status, error, created_at
            FROM transcriptions ORDER BY id DESC LIMIT %s
            """,
            (limit,),
        )
        rows = cur.fetchall()
    return [dict(row) for row in rows]


# --------------------------------------------------------------------------
# Pipeline stages
# --------------------------------------------------------------------------

def get_openai_client():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set")
    return OpenAI(api_key=api_key)


def download_reel(url, tmpdir):
    """Download the reel with yt-dlp and return the local video file path."""
    outtmpl = os.path.join(tmpdir, "%(id)s.%(ext)s")
    ydl_opts = {
        "outtmpl": outtmpl,
        "format": "mp4/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }

    cookies_file = os.environ.get("YTDLP_COOKIES_FILE")
    if cookies_file:
        ydl_opts["cookiefile"] = cookies_file
    cookies_from_browser = os.environ.get("YTDLP_COOKIES_FROM_BROWSER")
    if cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_path = ydl.prepare_filename(info)
    except yt_dlp.utils.DownloadError as exc:
        raise RuntimeError(f"yt-dlp failed to download the reel: {exc}") from exc

    if not os.path.exists(video_path):
        raise RuntimeError(f"yt-dlp reported success but no file was found at {video_path}")
    return video_path


def extract_audio(video_path, tmpdir):
    """Extract a mono 16kHz mp3 audio track from the video with ffmpeg."""
    audio_path = os.path.join(tmpdir, "audio.mp3")
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", video_path,
                "-vn",
                "-acodec", "libmp3lame",
                "-ar", "16000",
                "-ac", "1",
                audio_path,
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is not installed or not on PATH") from exc

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-2000:]}")
    if not os.path.exists(audio_path):
        raise RuntimeError("ffmpeg reported success but no audio file was produced")
    return audio_path


def transcribe_audio(audio_path, client):
    """Send the audio file to OpenAI Whisper and return the raw transcript."""
    with open(audio_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="text",
        )
    text = transcript if isinstance(transcript, str) else str(transcript)
    return text.strip()


def clean_transcript(raw_text, client):
    """Apply the content cleanup rules via an OpenAI chat completion."""
    response = client.chat.completions.create(
        model=CLEAN_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": CLEANUP_SYSTEM_PROMPT},
            {"role": "user", "content": raw_text},
        ],
    )
    return response.choices[0].message.content.strip()


def run_pipeline(url):
    """Run the full download -> extract -> transcribe -> clean pipeline."""
    client = get_openai_client()
    with tempfile.TemporaryDirectory(prefix="reel_") as tmpdir:
        video_path = download_reel(url, tmpdir)
        audio_path = extract_audio(video_path, tmpdir)
        raw_text = transcribe_audio(audio_path, client)
        cleaned_text = clean_transcript(raw_text, client)
    return raw_text, cleaned_text


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html", history=get_history())


@app.route("/transcribe", methods=["POST"])
def transcribe():
    payload = request.get_json(silent=True) or request.form
    url = (payload.get("url") or "").strip()

    if not url:
        return jsonify({"status": "error", "error": "Please paste an Instagram reel URL."}), 400

    try:
        raw_text, cleaned_text = run_pipeline(url)
    except Exception as exc:  # noqa: BLE001 - surface any pipeline failure to the caller
        error_message = str(exc)
        app.logger.error("Transcription failed for %s:\n%s", url, traceback.format_exc())
        save_attempt(url, None, None, "error", error_message)
        return jsonify({"status": "error", "error": error_message}), 500

    save_attempt(url, raw_text, cleaned_text, "success", None)
    return jsonify({"status": "success", "raw_text": raw_text, "cleaned_text": cleaned_text})


@app.route("/transcribe/batch", methods=["POST"])
def transcribe_batch():
    payload = request.get_json(silent=True) or {}
    raw_urls = payload.get("urls") or []
    if not isinstance(raw_urls, list):
        return jsonify({"status": "error", "error": "urls must be a list."}), 400

    seen = set()
    urls = []
    for raw_url in raw_urls:
        url = (raw_url or "").strip() if isinstance(raw_url, str) else ""
        if url and url not in seen:
            seen.add(url)
            urls.append(url)

    if not urls:
        return jsonify({"status": "error", "error": "Please paste at least one URL."}), 400

    def generate():
        for url in urls:
            try:
                raw_text, cleaned_text = run_pipeline(url)
            except Exception as exc:  # noqa: BLE001 - surface any pipeline failure to the caller
                error_message = str(exc)
                app.logger.error("Transcription failed for %s:\n%s", url, traceback.format_exc())
                save_attempt(url, None, None, "error", error_message)
                yield json.dumps({"url": url, "status": "error", "error": error_message}) + "\n"
                continue

            save_attempt(url, raw_text, cleaned_text, "success", None)
            yield json.dumps({
                "url": url,
                "status": "success",
                "raw_text": raw_text,
                "cleaned_text": cleaned_text,
            }) + "\n"

    return Response(stream_with_context(generate()), mimetype="application/x-ndjson")


@app.route("/history")
def history():
    return jsonify(get_history())


if DATABASE_URL:
    init_db()
else:
    app.logger.warning("DATABASE_URL is not set - history will not be readable/writable until it is configured.")

if __name__ == "__main__":
    app.run(debug=True, port=int(os.environ.get("PORT", 5001)))
