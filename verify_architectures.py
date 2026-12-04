import torch
from configs.micro_config import MicroConfig
from src.model.transformer import MicroLLM
from configs.scale_1b_config import Scale1BConfig
from src.model_1b.transformer_1b import Scale1BTransformer

def verify():
    print("=== 1. Verifying Phase 1 (7.2M MicroLLM) ===")
    cfg_micro = MicroConfig()
    model_micro = MicroLLM(cfg_micro)
    micro_params = sum(p.numel() for p in model_micro.parameters())
    x_micro = torch.randint(0, cfg_micro.vocab_size, (1, 16))
    logits_micro, _ = model_micro(x_micro)
    print(f"Phase 1 Status: OK | Parameters: {micro_params:,} | Output Shape: {logits_micro.shape}")

    print("\n=== 2. Verifying Phase 2 (~1.1B Scale1BTransformer with GQA) ===")
    cfg_1b = Scale1BConfig()
    model_1b = Scale1BTransformer(cfg_1b)
    scale_1b_params = model_1b.count_parameters()
    x_1b = torch.randint(0, cfg_1b.vocab_size, (1, 16))
    logits_1b, _ = model_1b(x_1b)
    print(f"Phase 2 Status: OK | Parameters: {scale_1b_params:,} | Output Shape: {logits_1b.shape}")

if __name__ == "__main__":
    verify()