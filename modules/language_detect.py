from langdetect import detect, DetectorFactory, LangDetectException

# ✅ Make langdetect deterministic (it uses random seeds internally)
DetectorFactory.seed = 0

# ─────────────────────────────────────────────
# 📖 ROMANIZED TELUGU WORD LIST
# Common Telugu words in Latin script that appear when Google STT
# transcribes Telugu speech using English recognizer.
# langdetect CANNOT detect romanized Telugu — it returns Italian,
# Dutch, Swahili, etc. This word list is the safety net.
# ─────────────────────────────────────────────
TELUGU_ROMANIZED_WORDS = {
    # question words
    "emi", "emiti", "ela", "evaru", "ekkada", "eppudu", "enduku", "enni",
    # pronouns
    "nenu", "nuvvu", "meeru", "atanu", "aame", "vaaru", "maaku", "maa",
    "naa", "mee", "mi", "tanu",
    # common verbs
    "cheppu", "cheppandi", "cheyyandi", "raa", "raandi", "po", "povali",
    "undi", "unnaru", "unnaaru", "ledu", "kaadu", "kavali", "ivvu",
    "velthanu", "vasthanu", "chesthanu", "cheyyi", "chaduvuthanu",
    "teliyadu", "telusu", "cheppandi", "chudandi", "pettandi",
    "vellali", "vastundi", "vaccharu", "vachindi",
    # common nouns / adjectives
    "gurinchi", "manchidi", "baagundi", "dhanyavadalu", "namaskaram",
    "okkasari", "prathi", "anni", "koncham", "chala", "baaga",
    "pillalu", "intlo", "bayata", "okati", "rendu", "moodu",
    # common phrases / particles
    "inka", "kuda", "matram", "ante", "aithe", "leka", "mari",
    "akkada", "ikkada", "appudu", "ippudu",
    # countries / places in Telugu context
    "bharatdesam", "bharath", "hyderabad",
}

# If >= this fraction of words match romanized Telugu → classify as Telugu
TELUGU_WORD_RATIO = 0.30


def _is_romanized_telugu(text: str) -> bool:
    """
    Check if text looks like romanized Telugu by matching against
    common Telugu words written in Latin script.
    """
    words = text.lower().replace(",", " ").replace(".", " ").split()
    if not words:
        return False

    matched = sum(1 for w in words if w in TELUGU_ROMANIZED_WORDS)
    ratio = matched / len(words)

    if ratio >= TELUGU_WORD_RATIO:
        print(f"   [romanized telugu check]: {matched}/{len(words)} = {ratio:.2f} → Telugu")
        return True
    return False


def detect_language(text: str) -> str:
    """
    Dynamically detect whether text is Telugu ('te') or English ('en').

    Pipeline (in priority order):
      1. Script check       — if any Telugu Unicode chars exist → 'te' instantly
      2. Romanized check    — if common Telugu words in Latin script → 'te'
      3. langdetect         — statistical n-gram model for everything else
      4. Fallback           — default to 'en' if detection fails or is ambiguous
    """

    if not text or not text.strip():
        return "en"

    # ─────────────────────────────────────────────
    # Step 1: Fast Unicode script check
    # Telugu Unicode block: U+0C00 – U+0C7F
    # ─────────────────────────────────────────────
    if any('\u0C00' <= ch <= '\u0C7F' for ch in text):
        return "te"

    # ─────────────────────────────────────────────
    # Step 2: Romanized Telugu word matching
    # langdetect FAILS on romanized Telugu (returns it, nl, sw, etc.)
    # This catches phrases like "gurinchi cheppu", "nenu velthanu"
    # ─────────────────────────────────────────────
    if _is_romanized_telugu(text):
        return "te"

    # ─────────────────────────────────────────────
    # Step 3: Statistical language detection
    # langdetect works on n-gram character distributions
    # ─────────────────────────────────────────────
    try:
        lang = detect(text)
        # langdetect returns ISO 639-1 codes: 'te', 'en', etc.
        if lang == "te":
            return "te"
        return "en"
    except LangDetectException:
        # Too short or ambiguous — fall through to default
        return "en"


# ===============================
# 🧪 Quick self-test
# ===============================
if __name__ == "__main__":
    tests = [
        # Telugu Unicode
        ("నమస్కారం", "te"),
        ("మీరు ఎక్కడ ఉన్నారు", "te"),
        # Romanized Telugu (the problem cases!)
        ("gurinchi cheppu", "te"),
        ("india gurinchi cheppu", "te"),
        ("nenu school ki velthanu", "te"),
        ("idi chala manchidi", "te"),
        ("meeru ekkada unnaru", "te"),
        # English
        ("hello how are you", "en"),
        ("what is the weather today", "en"),
        ("tell me about India", "en"),
        ("my name is ravi", "en"),
    ]
    for text, expected in tests:
        result = detect_language(text)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{text}' → {result} (expected {expected})")