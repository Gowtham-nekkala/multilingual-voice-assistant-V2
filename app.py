# app.py — relevant section showing correct startup + conversation loop

from modules.speech_to_text import get_speech_input, calibrate_once
from modules.text_to_speech import speak
from modules.translate import to_english, from_english
from modules.ai_engine import generate_response

def run_assistant():
    print("\n🚀 Offline Bilingual Voice Assistant Started (EN + TE)\n")

    # ✅ Calibrate mic ONCE at startup — not inside the loop
    calibrate_once()

    while True:
        # Each call is fully stateless — language detected fresh every turn
        text, lang = get_speech_input()

        if text is None:
            print("❌ Ignored (invalid input)")
            continue

        print(f"👤 User ({lang}): {text}")

        # Translate to English for the model if Telugu
        if lang == "te":
            english_text = to_english(text)
            print(f"🔁 Translated to EN: {english_text}")
        else:
            english_text = text

        # Generate response in English
        response_en = generate_response(english_text)

        # Translate response back if user spoke Telugu
        if lang == "te":
            response = from_english(response_en, "te")
            print(f"🤖 Response (Telugu): {response}")
        else:
            response = response_en
            print(f"🤖 Response (English): {response}")

        # Speak in detected language
        speak(response, lang=lang)


if __name__ == "__main__":
    run_assistant()