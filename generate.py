# generate.py

import torch
from tokenizers import Tokenizer

from gpt_cpu import GPT, GPTConfig


# ================================
# LOAD TOKENIZER
# ================================

tokenizer = Tokenizer.from_file("tokenizer.json")

vocab_size = tokenizer.get_vocab_size()

EOS_ID = tokenizer.token_to_id("[EOS]")  # optional


# ================================
# MODEL CONFIG (MUST MATCH TRAIN.PY)
# ================================

config = GPTConfig(
    vocab_size = vocab_size,
    block_size = 256,

    n_layer = 4,
    n_head  = 4,
    n_embd  = 256,

    dropout = 0.0   # No dropout in inference
)


model = GPT(config)


# ================================
# LOAD WEIGHTS
# ================================

ckpt = torch.load("checkpoint.pt", map_location="cpu")

model.load_state_dict(ckpt["model"])

print("Loaded checkpoint at step:", ckpt["step"])


# ================================
# DEVICE
# ================================

device = "cuda" if torch.cuda.is_available() else "cpu"

model.to(device)
model.eval()

print("Using device:", device)


# ================================
# GENERATE FUNCTION
# ================================

@torch.no_grad()
def generate(
    prompt,
    max_new=250,        # Longer output
    temperature=1.0,    # More creativity
    top_k=40
):

    if temperature <= 0:
        temperature = 1.0


    # Encode prompt
    ids = tokenizer.encode(prompt).ids

    x = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )


    for _ in range(max_new):

        # Crop context
        if x.size(1) > config.block_size:
            x = x[:, -config.block_size:]


        # Forward
        logits, _ = model(x)

        logits = logits[:, -1, :] / temperature


        # Top-k sampling
        if top_k is not None and top_k > 0:

            v, _ = torch.topk(logits, top_k)

            logits[logits < v[:, [-1]]] = -float("inf")


        # Softmax
        probs = torch.softmax(logits, dim=-1)


        # -----------------------------
        # Reduce early EOS stopping
        # -----------------------------
        if EOS_ID is not None:
            probs[0, EOS_ID] *= 0.05   # Strong penalty


        # Normalize again
        probs = probs / probs.sum()


        # Sample
        next_id = torch.multinomial(probs, 1)


        # Stop on EOS (after some tokens)
        if EOS_ID is not None and x.size(1) > 20:
            if next_id.item() == EOS_ID:
                break


        x = torch.cat([x, next_id], dim=1)


    # Decode clean text
    text = tokenizer.decode(
        x[0].tolist(),
        skip_special_tokens=True
    )

    return text


# ================================
# INTERACTIVE MODE
# ================================

if __name__ == "__main__":

    print("\n=== Custom GPT Story Generator ===")
    print("Tips:")
    print("- Try: 'Once upon a time...'")
    print("- Try: 'Write a story about...'")
    print("- Type 'exit' to quit\n")


    while True:

        prompt = input("You: ").strip()


        if prompt.lower() in ["exit", "quit"]:
            print("Goodbye 👋")
            break


        if len(prompt) == 0:
            print("Please enter some text.\n")
            continue


        # Improve weak prompts automatically
        if len(prompt.split()) < 4:
            prompt = "Write a short story about: " + prompt


        print("\nGenerating...\n")


        story = generate(prompt)


        print("Bot:\n")
        print(story)
        print("\n" + "-" * 60 + "\n")
