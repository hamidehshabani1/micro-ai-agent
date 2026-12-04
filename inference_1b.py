import os
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from configs.scale_1b_config import Scale1BConfig
from src.model_1b.transformer_1b import Scale1BTransformer


@torch.no_grad()
def generate_text(
    model: Scale1BTransformer,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_p: float = 0.9,
    device: str = "cpu",
):
    model.eval()
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    start_time = time.time()

    for _ in range(max_new_tokens):
        idx_cond = input_ids[:, -model.config.max_seq_len :]
        logits, _ = model(idx_cond)
        next_token_logits = logits[:, -1, :] / max(temperature, 1e-5)

        # اعمال Top-P (Nucleus Sampling)
        sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        next_token_logits[indices_to_remove] = float("-inf")

        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat((input_ids, next_token), dim=1)

        if next_token.item() == tokenizer.eos_token_id:
            break

    elapsed = time.time() - start_time
    tokens_generated = input_ids.shape[1] - len(tokenizer.encode(prompt))
    tps = tokens_generated / max(elapsed, 1e-5)
    decoded = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    return decoded, tokens_generated, tps


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Scale-1B Inference Engine ({device.upper()}) ===")

    config = Scale1BConfig()
    tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf")
    model = Scale1BTransformer(config).to(device)

    ckpt_path = "checkpoints_1b/scale_1b_step1000.pt"
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded trained checkpoint from {ckpt_path}")
    else:
        print("No checkpoint found yet; running with initialized weights to verify generation pipeline.")

    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = model.to(dtype=dtype)

    prompt = "Once upon a time"
    print(f"\nPrompt > {prompt}")
    output, n_tokens, tps = generate_text(model, tokenizer, prompt, max_new_tokens=20, device=device)
    print(f"Model  > {output}")
    print(f"\nStats: Generated {n_tokens} tokens at {tps:.2f} tokens/sec")


if __name__ == "__main__":
    main()