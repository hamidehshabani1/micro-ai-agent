import os
import torch
from tokenizers import Tokenizer
from configs.micro_config import MicroConfig
from src.model.transformer import MicroLLM

def run_inference():
    device = "cpu"  # اجرای سبک روی CPU لوکال
    tok_path = "models/tokenizer.json"
    model_path = "models/micro_llm.pt"

    if not os.path.exists(tok_path) or not os.path.exists(model_path):
        raise FileNotFoundError("Model or Tokenizer not found! Train the model first.")

    tokenizer = Tokenizer.from_file(tok_path)
    cfg = MicroConfig()
    model = MicroLLM(cfg).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print("=== MicroLLM Local Inference (CPU) ===")
    print("Type an English prompt (e.g., 'Once upon a time') or 'exit' to quit.\n")

    bos_id = tokenizer.token_to_id("<|bos|>")

    while True:
        prompt = input("Prompt > ").strip()
        if prompt.lower() in ["exit", "quit"]:
            break
        if not prompt:
            continue

        input_ids = [bos_id] + tokenizer.encode(prompt).ids
        x = torch.tensor([input_ids], dtype=torch.long, device=device)

        with torch.no_grad():
            output_ids = model.generate(x, max_new_tokens=60, temperature=0.8, top_k=40)

        generated_text = tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)
        print(f"\nModel > {generated_text}\n" + "-" * 40)

if __name__ == "__main__":
    run_inference()