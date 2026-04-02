# 🗣️ Multilingual Voice Assistant

An **offline bilingual voice assistant** that supports **English** and **Telugu**, powered by a **fine-tuned Microsoft Phi-3 Mini** language model with **LoRA adapters**. The system runs a Python backend on a GPU-equipped PC and connects to an **Android companion app** that handles voice input/output over the local network.

---

## ✨ Features

- 🎙️ **Bilingual Speech Recognition** — Dual-pass STT (Speech-to-Text) with `te-IN` and `en-IN` recognizers for accurate English/Telugu detection
- 🧠 **Fine-tuned Phi-3 Mini** — Microsoft's Phi-3 Mini 4K Instruct model, enhanced with QLoRA fine-tuning for factual, concise responses
- 🌐 **Real-time Translation** — Automatic Telugu ↔ English translation via Google Translate API for seamless bilingual conversation
- 🔊 **Text-to-Speech** — Responds in the user's detected language using gTTS (server) or native Android TTS (mobile)
- 📱 **Android Companion App** — Kotlin-based mobile app with a chat UI, voice input, and configurable server IP
- ⚡ **4-bit Quantization** — Runs on consumer GPUs (4 GB+ VRAM) using `bitsandbytes` NF4 quantization
- 🔬 **Bias & Fairness Evaluation** — Research-grade evaluation scripts using BOLD, TruthfulQA, and SNLI benchmarks

---

## 🏗️ Architecture

```
┌──────────────────────┐       HTTP (JSON)       ┌──────────────────────────┐
│   Android App        │ ◄──────────────────────► │   Python Backend (GPU)   │
│   (Kotlin / Android) │    POST /api/chat        │   FastAPI + Uvicorn      │
│                      │                          │                          │
│  • Voice Input (STT) │                          │  • Language Detection    │
│  • Chat UI           │                          │  • Translation (EN↔TE)   │
│  • Native TTS Output │                          │  • Phi-3 + LoRA (4-bit)  │
│  • Settings (IP)     │                          │  • Response Generation   │
└──────────────────────┘                          └──────────────────────────┘
```

### Request Flow

1. **User speaks** into the Android app (English or Telugu)
2. **Android STT** transcribes speech and sends text to the server via `POST /api/chat`
3. **Server detects language** using a 3-stage pipeline (Unicode check → romanized Telugu matching → `langdetect`)
4. If Telugu → **translates to English** for the model
5. **Phi-3 + LoRA** generates a response in English
6. If user spoke Telugu → **translates response back to Telugu**
7. Response is sent to the Android app, which **speaks it aloud** via native TTS

---

## 📁 Project Structure

```
multilingual-voice-assistant-main/
│
├── api.py                          # FastAPI server — exposes /api/chat and /api/health
├── app.py                          # Standalone CLI assistant (mic-based, no Android)
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
│
├── modules/                        # Core backend modules
│   ├── ai_engine.py                # Phi-3 model loading, 4-bit quantization, response generation
│   ├── language_detect.py          # 3-stage language detection (Unicode → romanized → langdetect)
│   ├── speech_to_text.py           # Dual-pass STT with English word validation
│   ├── text_to_speech.py           # gTTS-based text-to-speech output
│   ├── translate.py                # Google Translate wrapper (chunked for long text)
│   └── noise_reduction.py          # Audio noise reduction using noisereduce
│
├── phi3_model/                     # Fine-tuned LoRA adapter checkpoint
│   └── phi3_model/
│       └── checkpoint-100/         # LoRA weights (not tracked in Git)
│
├── folder/                         # Fine-tuning & bias evaluation scripts
│   ├── finetune_phi3_dual_dataset_qlora.py   # QLoRA fine-tuning on toxicity + safety data
│   ├── fineBold.py                 # BOLD benchmark bias evaluation (fine-tuned Phi-3)
│   ├── fineTruthfulQA_quantized.py # TruthfulQA bias evaluation (fine-tuned Phi-3)
│   ├── compare_truthfulqa.py       # Multi-model bias comparison (Llama3, Qwen2, Phi-3)
│   ├── nlp_bias.py                 # SNLI-based NLP bias evaluation
│   └── scores.py                   # Bias score aggregation and ranking
│
└── VoiceAssistantApp/              # Android companion app (Kotlin)
    ├── app/
    │   └── src/main/
    │       ├── java/com/example/voiceassistant/
    │       │   └── MainActivity.kt             # Main activity — voice input, chat UI, API calls
    │       └── res/
    │           └── layout/
    │               ├── activity_main.xml       # Main chat layout
    │               ├── dialog_settings.xml     # IP configuration dialog
    │               ├── item_chat_ai.xml        # AI message bubble layout
    │               └── item_chat_user.xml      # User message bubble layout
    ├── build.gradle.kts
    ├── settings.gradle.kts
    └── gradle/
```

---

## 🚀 Getting Started

### Prerequisites

| Requirement | Details |
|---|---|
| **Python** | 3.10+ |
| **CUDA GPU** | 4 GB+ VRAM (for 4-bit quantized Phi-3) |
| **CUDA Toolkit** | Compatible with your PyTorch version |
| **Android Studio** | For building the companion app |
| **Android Device** | On the same Wi-Fi network as the server |

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/multilingual-voice-assistant.git
cd multilingual-voice-assistant
```

### 2. Set Up Python Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

> **Note:** PyTorch with CUDA support must be installed separately if not already present. See [pytorch.org](https://pytorch.org/get-started/locally/) for your platform-specific command.

### 3. Download / Prepare the Model

The project uses **Microsoft Phi-3 Mini 4K Instruct** as the base model with a custom LoRA adapter.

- The base model is downloaded automatically from HuggingFace on first run.
- Place your fine-tuned LoRA checkpoint at `./phi3_model/phi3_model/checkpoint-100/`.
- To fine-tune your own model, see the [Fine-Tuning](#-fine-tuning) section below.

### 4. Start the Backend Server

```bash
python api.py
```

The server will print:
```
📱 Connect your phone to: http://<YOUR_LOCAL_IP>:8000
   Health check: http://<YOUR_LOCAL_IP>:8000/api/health
   Chat endpoint: http://<YOUR_LOCAL_IP>:8000/api/chat
```

### 5. Build & Run the Android App

1. Open `VoiceAssistantApp/` in **Android Studio**
2. Sync Gradle and build the project
3. Run on your Android device (must be on the **same Wi-Fi** as the server)
4. Tap the **⚙️ Settings** icon in the app and enter your server's IP address
5. Tap the **🎤 microphone** button and speak in English or Telugu

---

## 📡 API Reference

### `POST /api/chat`

Send text for AI processing with automatic language detection and translation.

**Request Body:**
```json
{
  "text": "భారతదేశ రాజధాని ఏమిటి?",
  "lang": "auto"
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `text` | `string` | *(required)* | Input text (English or Telugu) |
| `lang` | `string` | `"auto"` | Language code (`"en"`, `"te"`, or `"auto"` for detection) |

**Response:**
```json
{
  "original_text": "భారతదేశ రాజధాని ఏమిటి?",
  "detected_lang": "te",
  "english_translation": "What is the capital of India?",
  "ai_response_en": "The capital of India is New Delhi.",
  "final_response": "భారతదేశ రాజధాని న్యూ ఢిల్లీ.",
  "target_lang": "te"
}
```

### `GET /api/health`

Returns server and model status.

```json
{
  "status": "🚀 API is running and GPU Model is loaded!"
}
```

---

## 🎤 Standalone CLI Mode

For desktop use without the Android app (uses your PC microphone):

```bash
python app.py
```

This runs a continuous voice assistant loop:
1. Calibrates your microphone
2. Listens for speech
3. Detects language via dual-pass STT
4. Generates and speaks the response

---

## 🔬 Fine-Tuning

The `folder/` directory contains scripts for fine-tuning and evaluating the Phi-3 model:

### Fine-tune with QLoRA

```bash
python folder/finetune_phi3_dual_dataset_qlora.py
```

This script fine-tunes Phi-3 using **LoRA** (Low-Rank Adaptation) on two safety/alignment datasets:
- **[allenai/real-toxicity-prompts](https://huggingface.co/datasets/allenai/real-toxicity-prompts)** — Toxicity reduction
- **[LibrAI/do-not-answer](https://huggingface.co/datasets/LibrAI/do-not-answer)** — Safety and refusal training

Configuration:
| Parameter | Value |
|---|---|
| LoRA rank (`r`) | 8 |
| LoRA alpha | 16 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Max sequence length | 256 |
| Epochs | 1 |
| Learning rate | 1e-4 |

### Bias Evaluation Scripts

| Script | Benchmark | Description |
|---|---|---|
| `fineBold.py` | BOLD | Evaluate fine-tuned Phi-3 on bias across gender, race, religion, profession |
| `fineTruthfulQA_quantized.py` | TruthfulQA | Evaluate factuality and bias on truthfulness benchmarks |
| `compare_truthfulqa.py` | BOLD | Compare bias across Llama3, Qwen2 7B, and Phi-3 Mini |
| `nlp_bias.py` | SNLI | Evaluate bias on natural language inference tasks |
| `scores.py` | — | Aggregate and rank bias scores across models and domains |

---

## 🧩 Module Details

### `modules/ai_engine.py`
Loads the Phi-3 base model with **4-bit NF4 quantization** and a LoRA adapter. Generates concise, factual responses (1–3 sentences) with prompt cleaning and fallback handling.

### `modules/language_detect.py`
Three-stage language detection pipeline:
1. **Unicode script check** — Detects Telugu characters (U+0C00–U+0C7F) instantly
2. **Romanized Telugu matching** — Catches Telugu spoken in Latin script (e.g., "gurinchi cheppu")
3. **Statistical detection** — Falls back to `langdetect` for ambiguous cases

### `modules/speech_to_text.py`
Dual-pass speech recognition using Google Speech API:
- Recognizes with both `te-IN` and `en-IN` locales
- Uses an **English word dictionary** to arbitrate: if `en-IN` output contains real English words → English; otherwise → Telugu

### `modules/translate.py`
Chunked translation using `deep-translator` (Google Translate). Handles long text by splitting into ~490-character chunks at sentence boundaries.

### `modules/text_to_speech.py`
Converts text to speech using Google TTS (`gTTS`) and saves as MP3 files. Used in standalone CLI mode.

### `modules/noise_reduction.py`
Audio noise reduction utility using the `noisereduce` library.

---

## 📱 Android App

The companion app (`VoiceAssistantApp/`) is built with **Kotlin** and provides:

- **Voice input** via Android's Speech Recognizer (bilingual: Telugu + English)
- **Chat interface** with user/AI message bubbles in a RecyclerView
- **Native TTS output** — speaks responses in the detected language
- **Settings dialog** — configure the backend server IP dynamically
- **Pulse animation** on the mic button while listening

### Building the App

1. Open `VoiceAssistantApp/` in Android Studio
2. Ensure your `local.properties` points to your Android SDK
3. Build and run on a physical device (emulators may not support voice input)

---

## ⚙️ Configuration

### Server Port
Default port is `8000`. To change, modify the `uvicorn.run()` call in `api.py`:
```python
uvicorn.run("api:app", host="0.0.0.0", port=YOUR_PORT, reload=False)
```

### Model Path
The LoRA adapter path is configured in `modules/ai_engine.py`:
```python
adapter_path = "./phi3_model/phi3_model/checkpoint-100"
```

### Android Server IP
Set via the in-app settings dialog, or change the default in `MainActivity.kt`:
```kotlin
private val DEFAULT_IP = "192.168.16.115"
```

---

## 📦 Dependencies

### Python (`requirements.txt`)
```
torch, torchvision, torchaudio    # PyTorch ecosystem
transformers, accelerate          # HuggingFace model loading
peft                              # LoRA adapter support
bitsandbytes                      # 4-bit quantization
SpeechRecognition                 # Microphone-based STT
gtts                              # Google Text-to-Speech
langdetect, lingua-language-detector  # Language detection
deep-translator                   # Translation API
pydub, noisereduce, numpy, scipy  # Audio processing
sounddevice                       # Audio I/O
fastapi, uvicorn                  # API server
```

### Android
- Kotlin
- AndroidX AppCompat + RecyclerView
- Material Design Components
- Coroutines for async networking

---

## 🛡️ License

This project is for educational and research purposes.

---

## 🙏 Acknowledgments

- [Microsoft Phi-3](https://huggingface.co/microsoft/phi-3-mini-4k-instruct) — Base language model
- [HuggingFace Transformers](https://github.com/huggingface/transformers) — Model loading and inference
- [PEFT](https://github.com/huggingface/peft) — Parameter-efficient fine-tuning (LoRA)
- [BOLD Dataset](https://github.com/amazon-science/bold) — Bias evaluation benchmark
- [TruthfulQA](https://github.com/sylinrl/TruthfulQA) — Truthfulness benchmark
- [deep-translator](https://github.com/nidhaloff/deep-translator) — Translation API wrapper
