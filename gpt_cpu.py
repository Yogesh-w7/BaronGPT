# gpt_cpu.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import math


# ---------------- CONFIG ----------------

@dataclass
class GPTConfig:

    vocab_size: int = 16000
    block_size: int = 256

    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256

    dropout: float = 0.1


# ---------------- RMSNorm ----------------

class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))


    def forward(self, x):

        rms = torch.rsqrt(
            x.pow(2).mean(-1, keepdim=True) + self.eps
        )

        return x * rms * self.weight


# ---------------- Attention ----------------

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()

        # Safety check
        assert config.n_embd % config.n_head == 0


        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head


        self.qkv = nn.Linear(
            config.n_embd,
            3 * config.n_embd,
            bias=False
        )

        self.proj = nn.Linear(
            config.n_embd,
            config.n_embd,
            bias=False
        )


        self.dropout = nn.Dropout(config.dropout)


        # Boolean causal mask (faster)
        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(
                    config.block_size,
                    config.block_size,
                    dtype=torch.bool
                )
            )
        )


    def forward(self, x):

        B, T, C = x.shape


        qkv = self.qkv(x)

        q, k, v = qkv.split(C, dim=2)


        q = q.view(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)


        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)


        att = att.masked_fill(
            ~self.mask[:T, :T],
            float("-inf")
        )


        att = F.softmax(att, dim=-1)

        att = self.dropout(att)


        y = att @ v


        y = y.transpose(1, 2).contiguous().view(B, T, C)


        return self.proj(y)


# ---------------- MLP ----------------

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()


        self.fc1 = nn.Linear(
            config.n_embd,
            4 * config.n_embd,
            bias=False
        )

        self.fc2 = nn.Linear(
            4 * config.n_embd,
            config.n_embd,
            bias=False
        )


        self.dropout = nn.Dropout(config.dropout)


    def forward(self, x):

        x = F.gelu(self.fc1(x))

        x = self.fc2(x)

        return self.dropout(x)


# ---------------- Block ----------------

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()


        self.norm1 = RMSNorm(config.n_embd)
        self.norm2 = RMSNorm(config.n_embd)

        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)


    def forward(self, x):

        x = x + self.attn(self.norm1(x))

        x = x + self.mlp(self.norm2(x))

        return x


# ---------------- GPT ----------------

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()


        self.config = config


        self.wte = nn.Embedding(
            config.vocab_size,
            config.n_embd
        )

        self.wpe = nn.Embedding(
            config.block_size,
            config.n_embd
        )


        self.dropout = nn.Dropout(config.dropout)


        self.blocks = nn.ModuleList([
            Block(config)
            for _ in range(config.n_layer)
        ])


        self.norm = RMSNorm(config.n_embd)


        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False
        )


        # Weight tying
        self.lm_head.weight = self.wte.weight


        self.apply(self._init_weights)


        # Precompute positions
        self.register_buffer(
            "pos_ids",
            torch.arange(config.block_size).unsqueeze(0)
        )


    def _init_weights(self, module):

        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)


        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)


    # ---------------- TRAIN ----------------

    def forward(self, idx, targets=None):

        B, T = idx.shape

        assert T <= self.config.block_size


        pos = self.pos_ids[:, :T].to(idx.device)


        x = self.wte(idx) + self.wpe(pos)

        x = self.dropout(x)


        for block in self.blocks:
            x = block(x)


        x = self.norm(x)


        logits = self.lm_head(x)


        loss = None


        if targets is not None:

            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )


        return logits, loss


    # ---------------- GENERATE ----------------

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        eos_id=None
    ):

        if temperature <= 0:
            temperature = 1.0


        for _ in range(max_new_tokens):


            idx_cond = idx[:, -self.config.block_size:]


            logits, _ = self(idx_cond)

            logits = logits[:, -1, :] / temperature


            if top_k is not None:

                v, _ = torch.topk(logits, top_k)

                logits[logits < v[:, [-1]]] = -float("inf")


            probs = F.softmax(logits, dim=-1)

            next_id = torch.multinomial(probs, 1)


            if eos_id is not None:
                if (next_id == eos_id).all():
                    break


            idx = torch.cat([idx, next_id], dim=1)


        return idx
