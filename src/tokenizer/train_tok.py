import os
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

def train_custom_tokenizer(vocab_size: int = 8192, save_path: str = "models/tokenizer.json"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    print("Downloading sample from TinyStories dataset...")
    # دانلود ۲۰ هزار داستان کوتاه برای آموزش سریع توکنایزر
    dataset = load_dataset("roneneldan/TinyStories", split="train[:20000]")
    
    # تعریف معماری توکنایزر BPE در سطح بایت (مشابه GPT-2 / Llama)
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    # تعریف توکن‌های ویژه (بسیار مهم برای فاز ۳ که مدل را به ایجنت تبدیل می‌کنیم)
    special_tokens = [
        "<|pad|>",
        "<|unk|>",
        "<|bos|>",        # شروع متن
        "<|eos|>",        # پایان متن
        "<|user|>",       # شروع پیام کاربر (برای فاز ایجنت)
        "<|assistant|>",  # شروع پاسخ ایجنت
        "<|tool_call|>",  # فراخوانی ابزار در فاز ۳
        "<|tool_result|>" # نتیجه ابزار در فاز ۳
    ]

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        min_frequency=2
    )

    def batch_iterator(batch_size=1000):
        for i in range(0, len(dataset), batch_size):
            yield dataset[i : i + batch_size]["text"]

    print(f"Training BPE Tokenizer (vocab_size={vocab_size})...")
    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)
    
    tokenizer.save(save_path)
    print(f"Tokenizer successfully saved to {save_path}!")

if __name__ == "__main__":
    train_custom_tokenizer()