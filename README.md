# Micro-AI-Agent: Scalable LLM Architecture & Agentic Tool-Calling Framework

A modular, end-to-end PyTorch implementation demonstrating the evolution from a lightweight **7.2M parameter MicroLLM** to a modern **1.05B parameter Grouped-Query Attention (GQA) Transformer**, culminating in a **ReAct / Tool-Calling AI Agent** core.

Each phase is strictly isolated so earlier baselines remain intact and runnable for educational demonstrations and architectural comparisons.

---

## Project Architecture & Phases

| Phase | Git Tag | Architecture & Key Features | Parameters | Entry Point |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | `v1.0-micro-7.2M` | Decoder-only Transformer, Standard Multi-Head Attention (MHA), RoPE, SwiGLU, Custom BPE Tokenizer | `7,212,288` | `inference.py` |
| **Phase 2** | `v2.0-scale-1.05B` | Isolated `src/model_1b/` architecture with **Grouped-Query Attention (GQA 4:1)**, RMSNorm, RoPE, SwiGLU, Mixed Precision (`fp16`/`bf16`), Gradient Checkpointing | `1,057,581,056` | `inference_1b.py` / `src/train_1b.py` |
| **Phase 3** | `v3.0-agentic-core` | Isolated `src/agent/` ReAct loop, safe Python `ToolRegistry` (`calculator`, `search_docs`, `get_current_time`), and structured SFT trajectory generator | Modular Agent Layer | `run_agent_demo.py` |

---

## Architectural Benchmark (CPU Baseline, Seq Len = 64)

| Model | Parameters | Attention Mechanism | KV-Cache Efficiency | Weights (MB) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase 1: MicroLLM** | `7,212,288` | MHA (`8Q / 8KV`) | 1x (Baseline) | `27.5 MB` | `9.08 ms` |
| **Phase 2: Scale-1B** | `1,057,581,056` | GQA (`32Q / 8KV`) | **4x Smaller KV Cache** | `4034.4 MB` | `881.37 ms` |

---

## Quick Start

### 1. Setup Environment
```bash
git clone [https://github.com/hamidehshabani1/micro-ai-agent.git](https://github.com/hamidehshabani1/micro-ai-agent.git)
cd micro-ai-agent
pip install -r requirements.txt
```

### 2. Verify Both Model Architectures
```bash
python verify_architectures.py
python benchmark_models.py
```

### 3. Run Phase 3 Agentic Tool-Calling Demo
```bash
python -m src.agent.sft_dataset
python run_agent_demo.py
```
