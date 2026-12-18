import time
import uuid
from typing import List, Optional
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer

from configs.micro_config import MicroConfig
from src.model.transformer import MicroLLM
from src.agent.guardrails import ContentGuardrail

app = FastAPI(title="Micro-AI-Agent OpenAI-Compatible API")

# --- Load Model, Tokenizer & Guardrail ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = "checkpoints_code/micro_code_sft.pt"
MODEL_NAME = "micro-ai-agent-code-sft"

print(f"Loading tokenizer and model on {DEVICE.upper()}...")
tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
config = MicroConfig()
config.vocab_size = checkpoint["vocab_size"]

model = MicroLLM(config).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

guardrail = ContentGuardrail()
print("Model loaded successfully and ready for OpenClaw!")


# --- OpenAI-Compatible Request Schemas ---
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_NAME
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.2
    max_tokens: Optional[int] = 80


@torch.no_grad()
def generate_reply(prompt: str, max_new_tokens: int = 80, temperature: float = 0.2) -> str:
    temp = max(temperature, 1e-4)
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
    start_len = input_ids.shape[1]

    for _ in range(max_new_tokens):
        logits, _ = model(input_ids)
        next_token_logits = logits[:, -1, :] / temp
        probs = torch.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_token], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break

    generated_ids = input_ids[0][start_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# --- Endpoints ---
@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "micro-ai-agent",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    user_text = req.messages[-1].content if req.messages else ""

    # بررسی ایمنی ورودی با Guardrail فاز ۳
    is_safe, reason = guardrail.check_input(user_text)
    if not is_safe:
        reply_text = f"Blocked by Guardrail: {reason}"
    else:
        prompt = f"### Instruction:\n{user_text}\n\n### Code:\n```python\n"
        raw_reply = generate_reply(
            prompt,
            max_new_tokens=req.max_tokens or 80,
            temperature=req.temperature if req.temperature is not None else 0.2,
        )
        _, reply_text = guardrail.check_output(raw_reply)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": reply_text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)