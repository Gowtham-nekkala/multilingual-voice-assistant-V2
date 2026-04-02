from deep_translator import GoogleTranslator

CHUNK_SIZE = 490


def _split_into_chunks(text: str, max_len: int = CHUNK_SIZE) -> list:
    sentences = text.replace("। ", ". ").split(". ")
    chunks = []
    current = ""

    for sentence in sentences:
        part = sentence.strip()
        if not part:
            continue
        candidate = (current + ". " + part).strip() if current else part
        if len(candidate) <= max_len:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            while len(part) > max_len:
                chunks.append(part[:max_len])
                part = part[max_len:]
            current = part

    if current:
        chunks.append(current.strip())

    return chunks


def to_english(text):
    chunks = _split_into_chunks(text)
    translated = []
    for chunk in chunks:
        try:
            result = GoogleTranslator(source='auto', target='en').translate(chunk)
            translated.append(result if result else chunk)
        except Exception as e:
            print(f"⚠️ Translation error: {e}")
            translated.append(chunk)
    return " ".join(translated)


def from_english(text, lang):
    chunks = _split_into_chunks(text)
    translated = []
    for chunk in chunks:
        try:
            result = GoogleTranslator(source='en', target=lang).translate(chunk)
            translated.append(result if result else chunk)
        except Exception as e:
            print(f"⚠️ Translation error: {e}")
            translated.append(chunk)
    return " ".join(translated)