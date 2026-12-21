# dataloader_cpu.py

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):

    def __init__(self, path, tokenizer, block_size):

        self.block_size = block_size

        ids = []

        # Read line-by-line (RAM safer)
        with open(path, "r", encoding="utf-8") as f:

            for line in f:
                ids.extend(tokenizer.encode(line).ids)


        self.tokens = torch.tensor(
            ids,
            dtype=torch.long
        )


    def __len__(self):

        return len(self.tokens) - self.block_size - 1


    def __getitem__(self, idx):

        # Sequential window
        x = self.tokens[
            idx : idx + self.block_size
        ]

        y = self.tokens[
            idx + 1 : idx + self.block_size + 1
        ]

        return x, y
