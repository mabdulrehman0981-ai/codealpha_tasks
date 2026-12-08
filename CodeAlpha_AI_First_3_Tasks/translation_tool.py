
import os
import requests
from dotenv import load_dotenv

load_dotenv()

LANGUAGES = {
    "Arabic": "ar",
    "Bengali": "bn",
    "Chinese (Simplified)": "zh",
    "English": "en",
    "French": "fr",
    "German": "de",
    "Hindi": "hi",
    "Italian": "it",
    "Japanese": "ja",
    "Persian": "fa",
    "Portuguese": "pt",
    "Russian": "ru",
    "Spanish": "es",
    "Turkish": "tr",
    "Urdu": "ur",
}

def translate_text(text: str, source: str, target: str) -> str:
    """Translate text through Google Cloud Translation or LibreTranslate REST API."""
    if not text or not text.strip():
        raise ValueError("Please enter some text to translate.")
    if source == target:
        return text

    google_key = os.getenv("GOOGLE_TRANSLATE_API_KEY")
    if google_key:
        url = "https://translation.googleapis.com/language/translate/v2"
        response = requests.post(
            url,
            params={"key": google_key},
            json={"q": text, "source": None if source == "auto" else source,
                  "target": target, "format": "text"},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        return payload["data"]["translations"][0]["translatedText"]

    endpoint = os.getenv("LIBRETRANSLATE_URL", "https://libretranslate.com/translate")
    api_key = os.getenv("LIBRETRANSLATE_API_KEY", "")
    body = {
        "q": text,
        "source": source,
        "target": target,
        "format": "text",
    }
    if api_key:
        body["api_key"] = api_key
    response = requests.post(endpoint, json=body, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if "translatedText" not in payload:
        raise RuntimeError(f"Unexpected translation API response: {payload}")
    return payload["translatedText"]
