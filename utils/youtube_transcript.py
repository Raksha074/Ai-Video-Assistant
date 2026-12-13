import os
import re
import requests
from youtube_transcript_api import YouTubeTranscriptApi


def is_youtube_url(source: str) -> bool:
    return "youtube.com" in source or "youtu.be" in source


def get_video_id(url: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([a-zA-Z0-9_-]{11})", url)
    if not match:
        raise ValueError("Invalid YouTube URL. Video ID nahi mila.")
    return match.group(1)


def fetch_youtube_transcript(url: str) -> str:
    api_key = os.getenv("SUPADATA_API_KEY")

    if api_key:
        resp = requests.get(
            "https://api.supadata.ai/v1/youtube/transcript",
            headers={"x-api-key": api_key},
            params={"url": url, "text": "true", "mode": "auto"},
            timeout=60,
        )
        if resp.status_code == 202:
            raise RuntimeError(
                "Video lambi hai aur captions nahi hain, Supadata AI background me transcript generate kar raha hai. "
                "Koi captions (CC) wali video try karein ya thodi der baad dobara run karein."
            )
        if resp.status_code != 200:
            raise RuntimeError(f"Supadata API error ({resp.status_code}): {resp.text}")

        data = resp.json()
        content = data.get("content", "")
        if isinstance(content, list):
            return " ".join(item.get("text", "") for item in content)
        return content

    # Fallback: direct fetch (sirf clean local IP par chalega)
    video_id = get_video_id(url)
    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id, languages=["en", "hi", "en-IN"])
    return " ".join(snippet.text for snippet in transcript)