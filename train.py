# train.py

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from tokenizers import Tokenizer


# ================================
# CONFIG
# ================================

USE_CUSTOM_GPT = True   # True = your model, False = HuggingFace

BLOCK_SIZE = 256
BATCH_SIZE = 8          # Use 4–8 for CPU
TOTAL_STEPS = 15000
LR = 3e-4
SAVE_EVERY = 1000


# ================================
# LOAD MODEL
# ================================

if USE_CUSTOM_GPT:

    from gpt_cpu import GPT, GPTConfig

    tokenizer = Tokenizer.from_file("tokenizer.json")

    config = GPTConfig(
        vocab_size = tokenizer.get_vocab_size(),
        block_size = BLOCK_SIZE,

        n_layer = 4,
        n_head  = 4,
        n_embd  = 256,

        dropout = 0.1,
    )

    model = GPT(config)

else:

    from transformers import GPT2Config, GPT2LMHeadModel

    tokenizer = Tokenizer.from_file("tokenizer.json")

    config = GPT2Config(
        vocab_size = tokenizer.get_vocab_size(),
        n_positions = BLOCK_SIZE,
        n_ctx = BLOCK_SIZE,

        n_embd = 256,
        n_layer = 6,
        n_head = 8,
    )

    model = GPT2LMHeadModel(config)


# ================================
# DEVICE
# ================================

device = "cuda" if torch.cuda.is_available() else "cpu"

model.to(device)

print("Using device:", device)
print("Custom GPT:", USE_CUSTOM_GPT)


# ================================
# DATASET
# ================================

class TextDataset(Dataset):

    def __init__(self, path, tokenizer, block_size):

        self.block_size = block_size

        ids = []

        # RAM-safe loading
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                ids.extend(tokenizer.encode(line).ids)

        self.tokens = torch.tensor(ids, dtype=torch.long)


    def __len__(self):

        return len(self.tokens) - self.block_size - 1


    def __getitem__(self, idx):

        x = self.tokens[idx : idx + self.block_size]
        y = self.tokens[idx + 1 : idx + self.block_size + 1]

        return x, y


dataset = TextDataset(
    "data.txt",
    tokenizer,
    BLOCK_SIZE
)


loader = DataLoader(
    dataset,
    batch_size = BATCH_SIZE,
    shuffle = True,
    num_workers = 0
)


# ================================
# OPTIMIZER
# ================================

optimizer = AdamW(
    model.parameters(),
    lr = LR,
    weight_decay = 0.01
)


# ================================
# RESUME (OPTIONAL)
# ================================

start_step = 0

if os.path.exists("checkpoint.pt"):

    ckpt = torch.load("checkpoint.pt", map_location=device)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    start_step = ckpt["step"]

    print("Resumed from step:", start_step)


# ================================
# TRAINING
# ================================

model.train()

step = start_step
running_loss = 0


while step < TOTAL_STEPS:

    for x, y in loader:

        if step >= TOTAL_STEPS:
            break


        x = x.to(device)
        y = y.to(device)


        # ---- Forward ----

        if USE_CUSTOM_GPT:

            logits, loss = model(x, y)

        else:

            out = model(x, labels=y)

            loss = out.loss


        # ---- Backward ----

        optimizer.zero_grad()

        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )


        optimizer.step()


        # ---- Logging ----

        running_loss += loss.item()

        step += 1


        if step % 100 == 0:

            avg = running_loss / 100
            running_loss = 0

            print(f"Step {step:5d} | Loss {avg:.4f}")


        # ---- Save ----

        if step % SAVE_EVERY == 0:

            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step
                },
                "checkpoint.pt"
            )

            print("Checkpoint saved.")


# ================================
# FINAL SAVE
# ================================

torch.save(model.state_dict(), "final_model.pt")

print("Training complete.")
print("Final model saved.")
