# LLM Fine-Tuning — Local A100 Setup

QLoRA fine-tuning of an abliterated Llama 3 8B on an uncensored instruction dataset.

| Item | Value |
|------|-------|
| Base model | `failspy/Llama-3-8B-Instruct-abliterated` |
| Dataset | `ehartford/wizard_vicuna_70k_unfiltered` |
| Framework | Unsloth + TRL SFTTrainer |
| Method | QLoRA (4-bit, LoRA r=16) |
| Hardware | A100 80 GB |

---

## 1. Create the Python environment

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip setuptools wheel
```

## 2. Install PyTorch (CUDA 12.1 build — matches A100 drivers)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify CUDA is visible:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Install Unsloth + dependencies

```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install bitsandbytes xformers datasets huggingface_hub tqdm scipy sentencepiece protobuf
```

> **Note:** `xformers` must match your torch version. If you hit version conflicts run:
> `pip install xformers --index-url https://download.pytorch.org/whl/cu121`

## 4. (Optional) HuggingFace login

Some models require accepting a license on HF first.

```bash
huggingface-cli login
```

## 5. Run training

```bash
python train.py
```

Checkpoints are written to `./output/` every 500 steps.

Expected VRAM usage: ~18–25 GB (plenty of headroom on an 80 GB A100).
Expected time: ~3–5 h for one epoch over the full 70k dataset.

## 6. Test inference

```bash
python infer.py "Explain how buffer overflows work."
```

---

## File layout

```
finetuning-3000/
├── README.md
├── requirements.txt   # reference — see step 2/3 for install order
├── train.py           # main training script
├── infer.py           # quick inference test
└── output/            # created during training
```

## Key config knobs (top of train.py)

| Variable | Default | Notes |
|----------|---------|-------|
| `MAX_SEQ_LEN` | 2048 | raise to 4096 if needed, costs VRAM |
| `LORA_R` | 16 | raise to 32/64 for more capacity |
| `BATCH_SIZE` | 4 | safe for A100 80 GB |
| `LEARNING_RATE` | 2e-4 | standard for QLoRA |
| `NUM_TRAIN_EPOCHS` | 1 | start here, eval, then continue |
| `MAX_STEPS` | -1 (full epoch) | set e.g. `200` for a quick smoke test |
