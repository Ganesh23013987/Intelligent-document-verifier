
import re
import unicodedata


def normalize(text):
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", str(text))
    text = text.upper()
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()
