from gtts import gTTS
import os
from datetime import datetime

def speak(text, lang="en"):
    # Create unique filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = f"outputs/output_{timestamp}.mp3"

    tts = gTTS(text=text, lang=lang)
    tts.save(file_path)

    print(f"🔊 Saved: {file_path}")

    os.system(f"start {file_path}")  # Windows