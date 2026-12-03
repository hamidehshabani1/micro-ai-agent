import os
import time
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tokenizers import Tokenizer
from configs.micro_config import MicroConfig
from src.model.transformer import MicroLLM

class StoryDataset(Dataset):
    def __init__(self, texts, tokenizer, max_seq_len):
        self.tokens = []
        bos_id = tokenizer.token_to_id("<|bos|>")
        eos_id = tokenizer.token_to_id("<|eos|>")
        
        for text in texts:
            ids = [bos_id] + tokenizer.encode(text).ids + [eos_id]
            self.tokens.extend(ids)
            
        self.tokens = torch.tensor(self.tokens, dtype=torch.long)
        self.max_seq_len = max_seq_len

    def __len__(self):
        return (len(self.tokens) - 1) // self.max_seq_len

    def __getitem__(self, idx):
        start = idx * self.max_seq_len
        end = start + self.max_seq_len + 1
        chunk = self.tokens[start:end]
        return chunk[:-1], chunk[1:]

def train():
    cfg = MicroConfig()
    # تشخیص خودکار GPU کولب یا CPU لپ‌تاپ
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running training on device: {device.upper()}")

    tok_path = "models/tokenizer.json"
    if not os.path.exists(tok_path):
        raise FileNotFoundError("Tokenizer not found! Run `python -m src.tokenizer.train_tok` first.")
        
    tokenizer = Tokenizer.from_file(tok_path)
    
    # در حالت CPU برای تست سریع 2000 داستان و در GPU کل 50000 داستان لود می‌شود
    num_samples = 50000 if device == "cuda" else 2000
    print(f"Loading {num_samples} stories for training...")
    raw_data = load_dataset("roneneldan/TinyStories", split=f"train[:{num_samples}]")["text"]
    
    dataset = StoryDataset(raw_data, tokenizer, cfg.max_seq_len)
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    model = MicroLLM(cfg).to(device)
    print(f"Model initialized with {model.count_parameters():,} parameters.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.01)
    
    model.train()
    step = 0
    max_steps = cfg.max_steps if device == "cuda" else 50  # روی CPU فقط 50 قدم تست می‌زنیم
    start_time = time.time()

    print(f"Starting training for {max_steps} steps...")
    while step < max_steps:
        for x, y in dataloader:
            if step >= max_steps:
                break
                
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % 10 == 0 or step == max_steps - 1:
                elapsed = time.time() - start_time
                print(f"Step {step:4d}/{max_steps} | Loss: {loss.item():.4f} | Time: {elapsed:.1f}s")
                
            step += 1

    os.makedirs("models", exist_ok=True)
    save_file = "models/micro_llm.pt"
    torch.save(model.state_dict(), save_file)
    print(f"Training complete! Model weights saved to {save_file}")

if __name__ == "__main__":
    train()