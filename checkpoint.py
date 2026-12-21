#checkpoint.py
import torch
import os

def save_checkpoint(model, optimizer, step, path="checkpoints"):
    os.makedirs(path, exist_ok=True)

    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
    }, f"{path}/ckpt_{step}.pt")

    print(f"Saved checkpoint: {path}/ckpt_{step}.pt")


def load_checkpoint(model, optimizer, file, device="cpu"):
    ckpt = torch.load(file, map_location=device)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    print(f"Loaded checkpoint from step {ckpt['step']}")

    return ckpt["step"]
