# Micro-AI-Agent: Scalable LLM Architecture, Agentic Tool-Calling & OpenClaw Integration

A modular, end-to-end PyTorch implementation demonstrating the evolution from a lightweight **7.2M parameter MicroLLM** to a modern **1.05B parameter Grouped-Query Attention (GQA) Transformer**, a **ReAct / Tool-Calling AI Agent** with safety guardrails, a **Code SFT (Supervised Fine-Tuning)** pipeline for Python syntax acquisition, and an **OpenAI-Compatible API server** for **OpenClaw** and external agent integration.

Each phase is strictly isolated so earlier baselines remain intact and runnable for educational demonstrations and architectural comparisons.

---

## Project Architecture & Phases

| Phase | Git Tag | Architecture & Key Features | Parameters / Type | Entry Point |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | `v1.0-micro-7.2M` | Decoder-only Transformer, Standard Multi-Head Attention (MHA), RoPE, SwiGLU, Custom BPE Tokenizer | `7,212,288` | `inference.py` |
| **Phase 2** | `v2.0-scale-1.05B` | Isolated `src/model_1b/` architecture with **Grouped-Query Attention (GQA 4:1)**, RMSNorm, RoPE, SwiGLU, Mixed Precision (`fp16`/`bf16`), Gradient Checkpointing | `1,057,581,056` | `inference_1b.py` / `src/train_1b.py` |
| **Phase 3** | `v3.0-agentic-core` | Isolated `src/agent/` ReAct loop, safe Python `ToolRegistry` (`calculator`, `search_docs`, `get_current_time`), `ContentGuardrail` (bilingual EN/FA input/output filtering & prompt injection protection), and SFT trajectory generator | Modular Agent Layer | `run_agent_demo.py` |
| **Phase 4** | `v4.0-code-sft` | Code Supervised Fine-Tuning pipeline (`prepare_code_data.py`, `train_code_sft.py`, `inference_code.py`) training MicroLLM on Python coding instructions | MicroLLM + Code SFT | `inference_code.py` |
| **Phase 5** | `v5.0-openclaw-api` | OpenAI-Compatible API server (`serve_openai_api.py` via FastAPI/Uvicorn) exposing `/v1/models` and `/v1/chat/completions` with `ContentGuardrail` for **OpenClaw** and OpenAI SDK integration | Local API Server | `serve_openai_api.py` |

---

## Architectural Benchmark (CPU Baseline, Seq Len = 64)

| Model | Parameters | Attention Mechanism | KV-Cache Efficiency | Weights (MB) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase 1: MicroLLM** | `7,212,288` | MHA (`8Q / 8KV`) | 1x (Baseline) | `27.5 MB` | `9.08 ms` |
| **Phase 2: Scale-1B** | `1,057,581,056` | GQA (`32Q / 8KV`) | **4x Smaller KV Cache** | `4034.4 MB` | `881.37 ms` |

---

## Code SFT Training Progress (CPU, 60 Epochs)

| Epoch | Loss |
| :---: | :---: |
| 01 | `10.0309` |
| 15 | `4.0660` |
| 30 | `1.4329` |
| 45 | `0.4188` |
| 60 | **`0.1557`** |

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

### 3. Run Phase 3 Agentic Tool-Calling & Guardrails Demo
```bash
python -m src.agent.sft_dataset
python run_agent_demo.py
```

### 4. Run Phase 4 Code SFT Pipeline
```bash
python prepare_code_data.py
python train_code_sft.py
python inference_code.py
```

### 5. Run Phase 5 OpenAI-Compatible API Server (for OpenClaw)
Start the local API server in terminal 1:
```bash
python serve_openai_api.py
```
Then connect via **OpenClaw** or the Python OpenAI SDK test client in terminal 2:
```bash
python test_openclaw_client.py
```

#### Local API Configuration
- **Base URL:** `http://127.0.0.1:8000/v1`
- **Model Name:** `micro-ai-agent-code-sft`
- **API Key:** `local-dummy-key`
- **Interactive Docs (Swagger UI):** `http://127.0.0.1:8000/docs`