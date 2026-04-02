import speech_recognition as sr

# ===============================
# 🎙 RECOGNIZER SETUP
# ===============================
recognizer = sr.Recognizer()
recognizer.energy_threshold = 300
recognizer.dynamic_energy_threshold = False
recognizer.pause_threshold = 1.0
recognizer.phrase_threshold = 0.3
recognizer.non_speaking_duration = 0.5

_noise_calibrated = False


def calibrate_once():
    global _noise_calibrated
    if _noise_calibrated:
        return
    with sr.Microphone(sample_rate=16000) as source:
        print("🎤 Calibrating mic (one time)...")
        recognizer.adjust_for_ambient_noise(source, duration=1.0)
        print(f"✅ Mic calibrated (energy threshold: {recognizer.energy_threshold:.0f})")
    _noise_calibrated = True


# ===============================
# 🧠 CORE INSIGHT
# ===============================
# The ONLY reliable signal is whether te-IN returns native Telugu Unicode.
#
# Here is what actually happens:
#
#   You speak Telugu → te-IN → "భారతదేశ ప్రధానమంత్రి ఎవరు"  (Telugu Unicode) ✅
#   You speak English → te-IN → "టెల్ మీ అబౌట్ జాము"         (Telugu Unicode) ❌
#
# Both look like Telugu Unicode — so we CANNOT use te-IN output alone.
#
# But here is the key difference:
#
#   You speak Telugu → en-IN → "Bharat Desh Ka Pradhanmantri"  (gibberish/Hindi)
#   You speak English → en-IN → "tell me about Germany"         (real English) ✅
#
# So the decision rule is:
#   - If en-IN output looks like REAL English words → English
#   - Otherwise → Telugu (trust te-IN Unicode output)
#
# Real English detection = check against a common English word dictionary.
# No ML, no heuristics, no thresholds. Just: are these real English words?

# ===============================
# 📖 ENGLISH WORD VALIDATOR
# ===============================
# Common English words covering most natural speech.
# If >= ENGLISH_WORD_RATIO of words in en-IN output are real English → English.
ENGLISH_WORDS = {
    # question words
    "what", "who", "where", "when", "why", "how", "which", "whose",
    # verbs
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "have", "has", "had",
    "tell", "give", "show", "find", "make", "take", "get", "go",
    "say", "know", "think", "see", "come", "want", "look", "use",
    "can", "could", "will", "would", "should", "may", "might", "shall",
    # pronouns
    "i", "me", "my", "you", "your", "he", "she", "it", "we", "they",
    "him", "her", "his", "its", "our", "their", "them", "us",
    # articles / prepositions / conjunctions
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "up", "about", "into", "through", "during",
    "and", "or", "but", "if", "then", "so", "because", "while",
    "as", "not", "no", "nor",
    # common adjectives / adverbs
    "this", "that", "these", "those", "some", "any", "all", "both",
    "more", "most", "much", "many", "very", "just", "also", "too",
    "here", "there", "now", "then", "always", "never", "today",
    # common nouns
    "time", "year", "day", "way", "man", "woman", "child", "world",
    "life", "hand", "part", "place", "case", "week", "company",
    "name", "number", "night", "point", "home", "water", "room",
    "mother", "father", "people", "country", "city", "money",
    # countries / proper nouns that appear in English speech
    "india", "america", "germany", "china", "japan", "france",
    "england", "london", "delhi", "president", "minister", "prime",
    "capital", "population", "language", "history", "government",
}

# If this fraction of words are real English → call it English
ENGLISH_WORD_RATIO = 0.35


def is_real_english(text: str) -> bool:
    """
    Returns True if en-IN transcription looks like real English.
    Returns False if it looks like romanized Telugu, Hindi, or gibberish.

    Examples:
      "tell me about Germany"          → True  (real English words)
      "Bharat Desh Ka Pradhanmantri"   → False (no real English words)
      "India gurinchi cheppu"          → False (only "India" matches)
      "who is the prime minister"      → True
    """
    if not text:
        return False

    words = text.lower().split()
    if not words:
        return False

    matched = sum(1 for w in words if w in ENGLISH_WORDS)
    ratio = matched / len(words)

    print(f"   [english word ratio]: {matched}/{len(words)} = {ratio:.2f}")
    return ratio >= ENGLISH_WORD_RATIO


# ===============================
# 🎙 DUAL-PASS STT + ARBITRATION
# ===============================
def _recognize_dual(audio: sr.AudioData) -> tuple[str, str]:
    result_te = ""
    result_en = ""

    try:
        result_te = recognizer.recognize_google(audio, language="te-IN").strip()
        print(f"   [te-IN]: {result_te}")
    except sr.UnknownValueError:
        pass
    except sr.RequestError as e:
        print(f"⚠️  STT error (te): {e}")

    try:
        result_en = recognizer.recognize_google(audio, language="en-IN").strip()
        print(f"   [en-IN]: {result_en}")
    except sr.UnknownValueError:
        pass
    except sr.RequestError as e:
        print(f"⚠️  STT error (en): {e}")

    # Only one fired
    if result_te and not result_en:
        return result_te, "te"
    if result_en and not result_te:
        return result_en, "en"

    # Both fired — check if en-IN output is real English
    if result_te and result_en:
        if is_real_english(result_en):
            # en-IN gave real English words → user spoke English
            return result_en, "en"
        else:
            # en-IN gave gibberish/Hindi/romanized Telugu → user spoke Telugu
            # Trust te-IN which has proper Unicode Telugu
            return result_te, "te"

    return "", ""


# ===============================
# 🎤 MAIN ENTRY POINT
# ===============================
def get_speech_input() -> tuple[str, str] | tuple[None, None]:
    with sr.Microphone(sample_rate=16000) as source:
        print("🎤 Speak now...")
        try:
            audio = recognizer.listen(source, timeout=8, phrase_time_limit=12)
        except sr.WaitTimeoutError:
            print("❌ No speech detected (timeout)")
            return None, None

    print("🔄 Recognizing...")
    text, lang = _recognize_dual(audio)

    if not text:
        print("❌ Could not understand audio")
        return None, None

    lang_label = "Telugu" if lang == "te" else "English"
    print(f"📝 Recognized ({lang_label}): {text}")
    print(f"🌐 Detected Language: {lang}")
    return text, lang


# ===============================
# 🧪 Self-test
# ===============================
if __name__ == "__main__":
    tests = [
        # Simulates what en-IN returns for Telugu speech
        ("Bharat Desh Ka Pradhanmantri", False),   # your failing case
        ("India gurinchi cheppu", False),
        ("Neelu erangal UN", False),
        ("nenu school ki velthanu", False),
        # Simulates what en-IN returns for English speech
        ("tell me about Germany", True),
        ("what is the weather today", True),
        ("who is the prime minister of India", True),
        ("how are you doing", True),
        ("tell me about America", True),
    ]
    print("English Word Ratio Test:\n")
    for text, expected in tests:
        result = is_real_english(text)
        status = "✅" if result == expected else "❌"
        label = "English" if result else "Telugu"
        print(f"  {status} '{text}' → {label}")