from dataclasses import dataclass

@dataclass
class Scale1BConfig:
    # معماری ~1.1 میلیارد پارامتر (مشابه Llama-3.2-1B / TinyLlama-1.1B)
    vocab_size: int = 32000
    max_seq_len: int = 1024
    d_model: int = 2048
    n_layers: int = 22
    n_heads: int = 32       # تعداد هدهای Query
    n_kv_heads: int = 8     # تعداد هدهای Key/Value برای Grouped-Query Attention (نسبت 4 به 1)
    hidden_dim: int = 5632  # ابعاد لایه SwiGLU
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    # تنظیمات آموزش بهینه‌شده برای مدل بزرگ روی GPU
    batch_size: int = 2
    gradient_accumulation_steps: int = 16
    learning_rate: float = 3e-4
    max_steps: int = 1000
    use_gradient_checkpointing: bool = True