import os
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from configs.micro_config import MicroConfig
from src.model.transformer import MicroLLM


class CodeSFTDataset(Dataset):
    def __init__(self, file_path: str, tokenizer, max_len: int = 128):
        self.samples = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                tokens = tokenizer.encode(
                    data["text"],
                    truncation=True,
                    max_length=max_len,
                    padding="max_length",
                )
                self.samples.append(torch.tensor(tokens, dtype=torch.long))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx][:-1]
        y = self.samples[idx][1:]
        return x, y


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Code SFT Training on {device.upper()} ===")

    # استفاده از توکنایزر Llama-2 (همان توکنایزری که قبلاً کش شده است)
    tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = MicroConfig()
    # هماهنگ‌سازی سایز لغت‌نامه مدل با توکنایزر برای جلوگیری از خطای ایندکس
    config.vocab_size = tokenizer.vocab_size

    dataset = CodeSFTDataset("data/code_dataset.jsonl", tokenizer, max_len=128)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    model = MicroLLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    epochs = 60
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                ignore_index=tokenizer.pad_token_id,
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f}")

    os.makedirs("checkpoints_code", exist_ok=True)
    save_path = "checkpoints_code/micro_code_sft.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": config.vocab_size,
        },
        save_path,
    )
    print(f"\nSaved trained Code-SFT checkpoint to: {save_path}")


if __name__ == "__main__":
    main()