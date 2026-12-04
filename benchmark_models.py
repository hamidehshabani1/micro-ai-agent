import time
import torch
from configs.micro_config import MicroConfig
from src.model.transformer import MicroLLM
from configs.scale_1b_config import Scale1BConfig
from src.model_1b.transformer_1b import Scale1BTransformer


def measure_model(name: str, model: torch.nn.Module, vocab_size: int, seq_len: int, attention_type: str, kv_ratio: str, device: str):
    model = model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    param_memory_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    dummy_input = torch.randint(0, vocab_size, (1, seq_len), device=device)

    # Warmup
    with torch.no_grad():
        _ = model(dummy_input)

    # Timing over 5 forward passes
    iters = 5
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            _ = model(dummy_input)
    if device == "cuda":
        torch.cuda.synchronize()
    avg_ms = ((time.perf_counter() - start) / iters) * 1000

    return {
        "name": name,
        "params": params,
        "attention": attention_type,
        "kv_saving": kv_ratio,
        "memory_mb": param_memory_mb,
        "latency_ms": avg_ms,
    }


def run_benchmark():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seq_len = 64
    print(f"=== Architecture Benchmark (Device: {device.upper()} | Seq Len: {seq_len}) ===\n")

    cfg_1 = MicroConfig()
    m1 = MicroLLM(cfg_1)
    res_1 = measure_model(
        name="Phase 1: MicroLLM",
        model=m1,
        vocab_size=cfg_1.vocab_size,
        seq_len=seq_len,
        attention_type="MHA (8Q / 8KV)",
        kv_ratio="1x (Baseline)",
        device=device,
    )

    cfg_2 = Scale1BConfig()
    m2 = Scale1BTransformer(cfg_2)
    res_2 = measure_model(
        name="Phase 2: Scale-1B",
        model=m2,
        vocab_size=cfg_2.vocab_size,
        seq_len=seq_len,
        attention_type="GQA (32Q / 8KV)",
        kv_ratio="4x Smaller KV Cache",
        device=device,
    )

    header = f"{'Model':<20} | {'Parameters':>14} | {'Attention':<16} | {'KV-Cache':<20} | {'Weights (MB)':>12} | {'Latency (ms)':>12}"
    print(header)
    print("-" * len(header))
    for r in (res_1, res_2):
        print(
            f"{r['name']:<20} | {r['params']:>14,} | {r['attention']:<16} | {r['kv_saving']:<20} | {r['memory_mb']:>11.1f} | {r['latency_ms']:>11.2f}"
        )


if __name__ == "__main__":
    run_benchmark()