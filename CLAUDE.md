# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

QLoRA fine-tuning of `failspy/Llama-3-8B-Instruct-abliterated` on
`ehartford/wizard_vicuna_70k_unfiltered` using Unsloth on an A100 80 GB.

### Key files
- `train.py`  — training script; all config at top of file
- `infer.py`  — quick inference against `./output/`
- `README.md` — full setup and install instructions

### Environment
- Python 3.12 venv at `./venv/`
- Activate: `source venv/bin/activate`
- PyTorch must be installed with CUDA 12.1: see README step 2