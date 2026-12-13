
import re


def structure_text(text):

    if not text:
        return ""

    # Remove unwanted control characters
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)

    # Clean each line
    lines = []

    for line in text.splitlines():

        line = re.sub(r"\s+", " ", line)
        line = line.strip()

        if line:
            lines.append(line)

    return "\n".join(lines)
