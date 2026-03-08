"""
Quick inference test against the fine-tuned model.
Run after training completes.
"""

from unsloth import FastLanguageModel

MODEL_PATH  = "./output"
MAX_SEQ_LEN = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name    = MODEL_PATH,
    max_seq_length= MAX_SEQ_LEN,
    dtype         = None,
    load_in_4bit  = True,
)
FastLanguageModel.for_inference(model)  # enables 2x faster inference

def chat(prompt: str, max_new_tokens: int = 512) -> str:
    text = f"### Human:\n{prompt}\n\n### Assistant:\n"
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens = max_new_tokens,
        temperature    = 0.7,
        top_p          = 0.9,
        do_sample      = True,
        pad_token_id   = tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # strip the prompt prefix
    return decoded[len(text):].strip()


if __name__ == "__main__":
    import sys
    prompt = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Tell me something interesting."
    print(chat(prompt))
