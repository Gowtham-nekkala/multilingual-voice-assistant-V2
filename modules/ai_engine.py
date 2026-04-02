import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ===============================
# CONFIG
# ===============================
base_model = "microsoft/phi-3-mini-4k-instruct"
adapter_path = "./phi3_model/phi3_model/checkpoint-100"

print("\U0001f504 Loading Phi-3 with GPU optimization...")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\u26a1 Using device: {device}")

# ===============================
# TOKENIZER
# ===============================
try:
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
except Exception:
    tokenizer = AutoTokenizer.from_pretrained(base_model)

# ===============================
# 4-BIT QUANTIZATION
# ===============================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

# ===============================
# LOAD MODEL
# ===============================
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=bnb_config,
    device_map="auto",
    offload_folder="offload",
    offload_state_dict=True,
    low_cpu_mem_usage=True,
    use_cache=False,
    attn_implementation="eager"
)

print("\U0001f504 Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, adapter_path)
model.eval()

print("\u2705 GPU Model + Adapter Loaded Successfully!")

# ===============================
# SYSTEM PROMPT FOR FACTUAL RESPONSES
# ===============================
SYSTEM_PROMPT = (
    "You are a knowledgeable, factual assistant. "
    "Give accurate, direct answers based on verified facts. "
    "Keep responses concise (1-3 sentences). "
    "If you are not sure about something, say so honestly."
)


# ===============================
# GENERATE RESPONSE
# ===============================
def generate_response(prompt: str) -> str:
    try:
        formatted_prompt = (
            "<|system|>\n" + SYSTEM_PROMPT + "\n<|end|>\n"
            "<|user|>\n" + prompt + "\n<|end|>\n"
            "<|assistant|>\n"
        )

        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=80,
                temperature=0.2,
                do_sample=True,
                top_p=0.6,
                repetition_penalty=1.2,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                past_key_values=None,
            )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # ===============================
        # EXTRACT CLEAN RESPONSE
        # ===============================
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1]

        response = response.strip()

        # ===============================
        # REMOVE PROMPT LEAKS
        # ===============================
        unwanted_phrases = [
            "Give a short", "clear answer", "1-2 sentences",
            "Answer:", "Question:", SYSTEM_PROMPT,
        ]
        for phrase in unwanted_phrases:
            response = response.replace(phrase, "")

        if prompt.lower() in response.lower():
            response = response.replace(prompt, "")

        # ===============================
        # CLEAN FORMATTING
        # ===============================
        response = response.replace("\n", " ").strip()
        while response and not response[0].isalnum():
            response = response[1:]

        # ===============================
        # LIMIT TO 3 SENTENCES
        # ===============================
        sentences = [s.strip() for s in response.split(".") if len(s.strip()) > 5]
        response = ". ".join(sentences[:3]).strip()
        if not response.endswith("."):
            response += "."

        # ===============================
        # FALLBACK
        # ===============================
        if not response or len(response) < 5:
            response = "I'm not sure, but I can help if you rephrase the question."

        return response

    except Exception as e:
        print("\u274c Error:", e)
        return "Sorry, I couldn't process that."
