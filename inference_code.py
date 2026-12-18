import torch
from transformers import AutoTokenizer
from configs.micro_config import MicroConfig
from src.model.transformer import MicroLLM


@torch.no_grad()
def generate_code(model, tokenizer, prompt: str, max_new_tokens: int = 80, temperature: float = 0.7):
    model.eval()
    device = next(model.parameters()).device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    for _ in range(max_new_tokens):
        logits, _ = model(input_ids)
        next_token_logits = logits[:, -1, :] / temperature
        probs = torch.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_token], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break

    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_path = "checkpoints_code/micro_code_sft.pt"

    tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = MicroConfig()
    config.vocab_size = checkpoint["vocab_size"]

    model = MicroLLM(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_prompt = "### Instruction:\nWrite a Python function to check if a number is even or odd.\n\n### Code:\n```python\n"
    print("=== Testing Code-SFT MicroLLM ===")
    print(f"Prompt:\n{test_prompt}")
    print("--- Model Output ---")
    output = generate_code(model, tokenizer, test_prompt, max_new_tokens=60, temperature=0.5)
    print(output)


if __name__ == "__main__":
    main()