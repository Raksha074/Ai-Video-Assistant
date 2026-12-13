import io
import os
from groq import Groq
from pydub import AudioSegment

GROQ_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")

_client = None


def get_groq_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set in environment / .env")
        _client = Groq(api_key=api_key)
    return _client


def _compress_to_mp3_bytes(chunk_path: str) -> bytes:
    """Convert large WAV chunk to small 16kHz mono MP3 in memory (<25MB)."""
    audio = AudioSegment.from_file(chunk_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    buffer = io.BytesIO()
    audio.export(buffer, format="mp3", bitrate="64k")
    return buffer.getvalue()


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Transcribe one audio chunk using Groq's fast Whisper API.
    Works for both English and Hinglish.
    """
    client = get_groq_client()
    mp3_bytes = _compress_to_mp3_bytes(chunk_path)

    params = {
        "file": ("chunk.mp3", mp3_bytes),
        "model": GROQ_MODEL,
    }
    if language.lower() == "english":
        params["language"] = "en"

    transcription = client.audio.transcriptions.create(**params)
    return transcription.text.strip()


def transcribe_all(chunks: list, language: str = "english") -> str:
    full_transcript = ""

    print(f"Using Groq ({GROQ_MODEL}) for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        text = transcribe_chunk(chunk, language=language)
        full_transcript += text + " "

    print("Transcription complete.")
    return full_transcript.strip()