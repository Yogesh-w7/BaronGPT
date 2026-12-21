# chat.py

import torch
from tokenizers import Tokenizer

from gpt_cpu import GPT, GPTConfig


# ================================
# DEVICE
# ================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)


# ================================
# LOAD TOKENIZER
# ================================

tokenizer = Tokenizer.from_file("tokenizer.json")

vocab_size = tokenizer.get_vocab_size()

EOS_ID = tokenizer.token_to_id("[EOS]")


# ================================
# MODEL CONFIG (MUST MATCH TRAIN)
# ================================

config = GPTConfig(
    vocab_size = vocab_size,
    block_size = 256,

    n_layer = 4,
    n_head  = 4,
    n_embd  = 256,

    dropout = 0.0
)


model = GPT(config)


# ================================
# LOAD MODEL
# ================================

model.load_state_dict(
    torch.load("final_model.pt", map_location=device)
)

model.to(device)
model.eval()

print("Model loaded.")


# ================================
# GENERATION FUNCTION
# ================================

@torch.no_grad()
def generate_reply(
    prompt,
    max_new=150,
    temperature=0.9,
    top_k=40
):

    if temperature <= 0:
        temperature = 1.0


    ids = tokenizer.encode(prompt).ids

    x = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )


    for _ in range(max_new):

        if x.size(1) > config.block_size:
            x = x[:, -config.block_size:]


        logits, _ = model(x)

        logits = logits[:, -1, :] / temperature


        if top_k is not None and top_k > 0:

            v, _ = torch.topk(logits, top_k)

            logits[logits < v[:, [-1]]] = -float("inf")


        probs = torch.softmax(logits, dim=-1)

        next_id = torch.multinomial(probs, 1)


        if EOS_ID is not None:
            if next_id.item() == EOS_ID:
                break


        x = torch.cat([x, next_id], dim=1)


    text = tokenizer.decode(
        x[0].tolist(),
        skip_special_tokens=True
    )

    return text


# ================================
# CHAT LOOP
# ================================

print("\nCustom GPT Chat (type 'exit' to quit)\n")


history = ""


while True:

    user_input = input("You: ").strip()

    if user_input.lower() in ["exit", "quit"]:
        break


    # Simple context format
    prompt = history + f"User: {user_input}\nBot:"


    reply = generate_reply(prompt)


    # Extract last answer
    answer = reply[len(prompt):].strip()


    print("\nBot:", answer, "\n")


    # Save history (context)
    history += f"User: {user_input}\nBot: {answer}\n"
