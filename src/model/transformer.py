import torch
import torch.nn as nn
import torch.nn.functional as F
from configs.micro_config import MicroConfig
from src.model.layers import RMSNorm, SwiGLU
from src.model.attention import CausalSelfAttention, precompute_freqs_cis

class TransformerBlock(nn.Module):
    def __init__(self, config: MicroConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config.d_model, config.d_ff, dropout=config.dropout)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        # معماری Pre-Norm (استاندارد Llama): نرمال‌سازی قبل از Attention و FFN
        x = x + self.attn(self.attn_norm(x), freqs_cis)
        x = x + self.ffn(self.ffn_norm(x))
        return x

class MicroLLM(nn.Module):
    def __init__(self, config: MicroConfig):
        super().__init__()
        self.config = config
        
        # لایه تبدیل ID توکن‌ها به بردار
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        
        # پشته بلوک‌های ترنسفورمر
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        # نرمال‌سازی نهایی و هد خروجی
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Weight Tying: اشتراک وزن بین Embedding ورودی و لایه خروجی برای کاهش حجم مدل
        self.tok_embeddings.weight = self.output.weight

        # محاسبه پیش‌فرض فرکانس‌های RoPE و ذخیره در بافر مدل
        freqs_cis = precompute_freqs_cis(
            config.d_model // config.n_heads,
            config.max_seq_len * 2,
            config.rope_theta
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

        # مقداردهی اولیه استاندارد وزن‌ها
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        _, seq_len = idx.shape
        x = self.dropout(self.tok_embeddings(idx))
        
        freqs_cis = self.freqs_cis[:seq_len]
        for layer in self.layers:
            x = layer(x, freqs_cis)
            
        x = self.norm(x)
        logits = self.output(x)

        loss = None
        if targets is not None:
            # محاسبه Cross-Entropy Loss برای آموزش مدل
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int = 40):
        """تولید متن جدید توکن به توکن"""
        for _ in range(max_new_tokens):
            # برش متن اگر از حداکثر طول مجاز بیشتر شد
            idx_cond = idx if idx.size(1) <= self.config.max_seq_len else idx[:, -self.config.max_seq_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            
            # فیلتر کردن Top-K برای جلوگیری از تولید کلمات بی‌ربط
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
                
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            
        return idx

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)