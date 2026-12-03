# Micro AI Agent (From Scratch)

A modular decoder-only Transformer language model built from scratch in PyTorch (featuring RoPE, RMSNorm, SwiGLU, and a custom BPE tokenizer), designed to scale from a lightweight local model (~7.2M parameters) to a 1B+ parameter specialized AI agent with safety guardrails.


## Project Structure
- `configs/`: Model and training hyperparameters (`micro_config.py`).
- `src/model/`: Transformer architecture (`layers.py`, `attention.py`, `transformer.py`).
- `src/tokenizer/`: Custom Byte-Pair Encoding (BPE) tokenizer training script.
- `src/train.py`: Training loop with automatic CPU/CUDA detection.
- `inference.py`: Interactive local text generation script on CPU.

## Quickstart
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   python -m src.tokenizer.train_tok
   python -m src.train
   python inference.py
   ```