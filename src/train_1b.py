import os
import time
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from configs.scale_1b_config import Scale1BConfig
from src.model_1b.transformer_1b import Scale1BTransformer


class PackedTextDataset(Dataset):
    def __init__(self, token_ids: list, seq_len: int):
        self.seq_len = seq_len
        total_len = (len(token_ids) // (seq_len + 1)) * (seq_len + 1)
        data = torch.tensor(token_ids[:total_len], dtype=torch.long)
        self.chunks = data.view(-1, seq_len + 1)

    def __len__(self):
        return self.chunks.size(0)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        return chunk[:-1], chunk[1:]


def train_1b():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Phase 2: Training ~1.05B GQA Transformer on {device.upper()} ===")

    config = Scale1BConfig()
    if device == "cpu":
        print("Warning: Running 1B model on CPU is only for quick debugging (2 steps).")
        config.max_steps = 2
        config.max_seq_len = 128
        config.batch_size = 1
        config.gradient_accumulation_steps = 1

    # استفاده از توکنایزر استاندارد بدون نیاز به لاگین (سازگار با vocab_size=32000)
    tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    num_samples = 20000 if device == "cuda" else 100
    print(f"Loading {num_samples} samples from TinyStories...")
    raw_texts = load_dataset("roneneldan/TinyStories", split=f"train[:{num_samples}]")["text"]

    print("Tokenizing and packing dataset...")
    all_tokens = []
    for text in raw_texts:
        all_tokens.extend(tokenizer.encode(text, add_special_tokens=True))

    dataset = PackedTextDataset(all_tokens, config.max_seq_len)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
    print(f"Total packed chunks: {len(dataset)} (seq_len={config.max_seq_len})")

    # ساخت مدل ۱.۰۵ میلیاردی با دقت نیمه (fp16/bf16 روی GPU)
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model = Scale1BTransformer(config).to(device)
    if device == "cuda":
        model = model.to(dtype=dtype)

    print(f"Model initialized with {model.count_parameters():,} trainable parameters (dtype={dtype if device=='cuda' else torch.float32}).")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.1, betas=(0.9, 0.95))
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda" and dtype == torch.float16))

    model.train()
    step = 0
    micro_step = 0
    running_loss = 0.0
    start_time = time.time()
    optimizer.zero_grad(set_to_none=True)

    while step < config.max_steps:
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            with torch.amp.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                _, loss = model(x, y)
                loss = loss / config.gradient_accumulation_steps

            scaler.scale(loss).backward()
            running_loss += loss.item()
            micro_step += 1

            if micro_step % config.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % 10 == 0 or step == 1 or step == config.max_steps:
                    elapsed = time.time() - start_time
                    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device == "cuda" else 0.0
                    print(f"Step {step}/{config.max_steps} | Loss: {running_loss:.4f} | VRAM: {vram_gb:.2f} GB | Time: {elapsed:.1f}s")

                running_loss = 0.0
                if step >= config.max_steps:
                    break

    os.makedirs("checkpoints_1b", exist_ok=True)
    save_path = "checkpoints_1b/scale_1b_step1000.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
    }, save_path)
    print(f"\nPhase 2 checkpoint saved successfully to: {save_path}")


if __name__ == "__main__":
    train_1b()