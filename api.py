from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import socket

# Import logic from the local existing modules
from modules.ai_engine import generate_response
from modules.translate import to_english, from_english
from modules.language_detect import detect_language

app = FastAPI(title="Offline Bilingual Voice Assistant API", version="1.0.0")

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

print("\n🚀 Starting Fast STT-to-Text API Server for Mobile App...")

class ChatRequest(BaseModel):
    text: str
    lang: str = "auto"  # Default 'auto' letting the server detect it if needed

class ChatResponse(BaseModel):
    original_text: str
    detected_lang: str
    english_translation: str
    ai_response_en: str
    final_response: str
    target_lang: str

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    text = request.text
    
    # 1. Detect language if not explicitly provided
    lang = request.lang
    print(f"\n📱 Raw input: '{text}' (lang param: '{lang}')")
    if lang == "auto" or not lang:
        lang = detect_language(text)
    
    print(f"📱 Detected language: {lang} | Text: {text}")

    # 2. Translate to English for Phi-3 model if Telugu
    if lang == "te":
        english_text = to_english(text)
        print(f"🔁 Translated to EN: {english_text}")
    else:
        english_text = text

    # 3. Generate response in English using Phi-3 LoRA Checkpoint
    response_en = generate_response(english_text)

    # 4. Translate response back to user's native tongue if they spoke Telugu
    if lang == "te":
        final_response = from_english(response_en, "te")
        print(f"🤖 Response (Telugu): {final_response}")
    else:
        final_response = response_en
        print(f"🤖 Response (English): {final_response}")

    return ChatResponse(
        original_text=text,
        detected_lang=lang,
        english_translation=english_text,
        ai_response_en=response_en,
        final_response=final_response,
        target_lang=lang
    )

@app.get("/api/health")
async def health_check():
    return {"status": "🚀 API is running and GPU Model is loaded!"}

if __name__ == "__main__":
    local_ip = get_local_ip()
    print(f"\n📱 Connect your phone to: http://{local_ip}:8000")
    print(f"   Health check: http://{local_ip}:8000/api/health")
    print(f"   Chat endpoint: http://{local_ip}:8000/api/chat\n")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
