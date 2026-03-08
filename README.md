# LLM Fine-Tuning — ThunderCompute A100

QLoRA fine-tuning of an abliterated Llama 3 8B on an uncensored instruction dataset.

| Item | Value |
|------|-------|
| Base model | `failspy/Llama-3-8B-Instruct-abliterated` |
| Dataset | `ehartford/wizard_vicuna_70k_unfiltered` |
| Framework | Unsloth + TRL SFTTrainer |
| Method | QLoRA (4-bit, LoRA r=16) |
| Hardware | ThunderCompute A100 80 GB |

## Pre-installed on ThunderCompute (do NOT reinstall)

| Package | Version |
|---------|---------|
| PyTorch | 2.10.0+cu128 |
| CUDA | 12.8 |
| CUDA Driver | 580 |
| Python | 3.12 |
| NumPy, Pandas, JupyterLab | pre-installed |

> **Important:** ThunderCompute instances have PyTorch, CUDA, and scientific libraries
> pre-installed system-wide. Never reinstall torch or CUDA. If there are version
> conflicts, upgrade other packages to match — not the other way around.

---

## Setup (first time only)

### 1. Create the venv inheriting system packages

```bash
cd ~/finetuning-3000
python3 -m venv venv --system-site-packages
source venv/bin/activate
pip install --upgrade pip
```

The `--system-site-packages` flag makes the venv use the pre-installed torch/CUDA
instead of downloading a conflicting version.

### 2. Verify GPU is visible

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.__version__)"
# Expected: True  NVIDIA A100 80GB PCIe  2.10.0+cu128
```

### 3. Install Unsloth + dependencies

```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install bitsandbytes datasets huggingface_hub sentencepiece protobuf
```

No need to install `torch`, `xformers`, `numpy`, etc. — already on the system.

### 4. (Optional) HuggingFace login

Required if the model or dataset is gated.

```bash
huggingface-cli login
```

---

## Every session

```bash
source ~/finetuning-3000/venv/bin/activate
```

---

## Run training

```bash
python train.py
```

Checkpoints are written to `./output/` every 500 steps.
Expected VRAM usage: ~18–25 GB (80 GB available).
Expected time: ~3–5 h for one full epoch over 70k samples.

For a quick smoke test, set `MAX_STEPS = 200` at the top of `train.py`.

## Run inference

```bash
python infer.py "Your prompt here."
```

---

## File layout

```
finetuning-3000/
├── README.md
├── requirements.txt   # dependency reference only
├── train.py           # main training script (all config at top)
├── infer.py           # quick inference test
└── output/            # created during training (gitignored)
```

## Key config knobs (top of train.py)

| Variable | Default | Notes |
|----------|---------|-------|
| `MAX_SEQ_LEN` | 2048 | raise to 4096 if needed |
| `LORA_R` | 16 | raise to 32/64 for more capacity |
| `BATCH_SIZE` | 4 | safe for A100 80 GB |
| `LEARNING_RATE` | 2e-4 | standard for QLoRA |
| `NUM_TRAIN_EPOCHS` | 1 | start here, then continue |
| `MAX_STEPS` | -1 (full epoch) | set e.g. `200` for smoke test |

## Installed package versions (confirmed working)

| Package | Version |
|---------|---------|
| torch | 2.10.0+cu128 |
| unsloth | 2026.3.3 |
| transformers | 5.2.0 |
| trl | 0.24.0 |
| peft | 0.18.1 |
| bitsandbytes | 0.49.2 |
| datasets | 4.3.0 |
