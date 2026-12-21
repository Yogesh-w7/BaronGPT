<div align="center">

<br/>

# BaronGPT

**A decoder-only Transformer language model built from scratch in PyTorch.**

<sub>7.31M parameters  ·  16K Byte-Level BPE  ·  Causal Self-Attention  ·  RMSNorm  ·  GELU</sub>

<br/><br/>

<a href="https://huggingface.co/spaces/wyogesh009/barongpt-demo"><img src="https://img.shields.io/badge/Live_Demo-Hugging_Face-111827?style=for-the-badge&logo=huggingface&logoColor=FFD21E" alt="Live Demo"/></a>
 
<a href="https://github.com/Yogesh-w7/BaronGPT"><img src="https://img.shields.io/badge/Source-GitHub-111827?style=for-the-badge&logo=github&logoColor=FFFFFF" alt="GitHub"/></a>
 
<a href="#quick-start"><img src="https://img.shields.io/badge/Quick_Start-Setup-374151?style=for-the-badge" alt="Quick Start"/></a>

<br/><br/>

<a href="https://github.com/Yogesh-w7/BaronGPT/stargazers"><img src="https://img.shields.io/github/stars/Yogesh-w7/BaronGPT?style=flat-square&color=111827&labelColor=F3F4F6" alt="Stars"/></a>
<img src="https://img.shields.io/badge/PyTorch-F3F4F6?style=flat-square&logo=pytorch&logoColor=111827" alt="PyTorch"/>
<img src="https://img.shields.io/badge/Gradio-F3F4F6?style=flat-square&logo=gradio&logoColor=111827" alt="Gradio"/>
<img src="https://img.shields.io/badge/Status-9K_%2F_15K_Steps-111827?style=flat-square&labelColor=F3F4F6" alt="Training Status"/>

<br/><br/>

<a href="#demo">Demo</a>  · 
<a href="#architecture">Architecture</a>  · 
<a href="#training">Training</a>  · 
<a href="#quick-start">Quick Start</a>  · 
<a href="#roadmap">Roadmap</a>

<br/>

</div>

---

BaronGPT implements the core mechanics of GPT-style language models from first principles—without pretrained weights or high-level modeling wrappers. The repository spans tokenizer training, data preparation, next-token pretraining, checkpoint resumption, autoregressive sampling, and browser deployment.

| Parameters | Blocks | Heads | Embedding Dim | Context | Vocabulary |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `7.31M` | `4` | `4` | `256` | `256` | `16,000` |

---

## Demo

Try autoregressive generation directly in your browser on **[Hugging Face Spaces →](https://huggingface.co/spaces/wyogesh009/barongpt-demo)**

<details open>
<summary><b>Sample 1 — Story Generation</b></summary>
<br/>

```text
Prompt   : Once upon a time...
Output   : Once upon a time... Once upon a time there was a little girl named Lily.
           She had a toy box that she did not like to draw and find things outside.
           One day, she decided to draw about her toy box. She drew a big rainbow
           in her room and decided to draw it all over it. But her mom was still
           and told her that it was not a toy. Lily tried and tried to fold it.
```

</details>

<details>
<summary><b>Sample 2 — Text Continuation</b></summary>
<br/>

```text
Prompt   : The is small tree in forest
Output   : The is small tree in forest One day, a little boy was walking by.
           He saw the big red apple on the ground. The little boy had scared,
           so he decided to ask the rabbit for help to help.
```

</details>

<sub>Unedited outputs. Grammar, coherence, and repetition can be inconsistent due to the compact parameter budget (7.31M) and current training step count.</sub>

---

## Architecture

A pre-norm decoder-only Transformer with causal multi-head self-attention, `RMSNorm`, `GELU` feed-forward layers, residual pathways, and tied input/output embeddings.

```mermaid
flowchart LR
    classDef node fill:#FFFFFF,stroke:#CBD5E1,color:#0F172A,stroke-width:1px;
    classDef accent fill:#111827,stroke:#111827,color:#FFFFFF,stroke-width:1px;

    A["Text"]:::accent --> B["Byte-Level BPE\n16,000 vocab"]:::node
    B --> C["Token + Pos\nEmbeddings"]:::node
    C --> D["4× Transformer Block\nRMSNorm · Causal Attn · GELU FFN"]:::node
    D --> E["Final RMSNorm\n+ Tied LM Head"]:::node
    E --> F["Temp + Top-K\nSampling"]:::accent
```

<details>
<summary><b>Specifications & Tensor Trace</b></summary>
<br/>

| Parameter | Value |
| :--- | :--- |
| Architecture | Decoder-only Transformer |
| Total Parameters | `7,309,568` (`7.31M`) |
| Layers / Heads | `4` blocks · `4` heads (`64` head dim) |
| Model / FFN Dim | `256` / `1,024` |
| Max Context | `256` tokens |
| Normalization | `RMSNorm` (pre-norm) |
| Activation | `GELU` |
| Embeddings | Learned Token + Positional (weight-tied) |
| Dropout | `0.1` (training) |
| Special Tokens | `[PAD]` `[UNK]` `[BOS]` `[EOS]` `<\|system\|>` `<\|user\|>` `<\|assistant\|>` |

**Forward Shape Trace**  (`B` = batch, `T ≤ 256` = sequence length)

```text
[B, T]  →  [B, T, 256]  →  [B, 4, T, 64]  →  [B, T, 1024]  →  [B, T, 256]  →  [B, T, 16000]
 IDs        Embeddings       Multi-Head          FFN            Residual        Logits
```

</details>

---

## Training

`9,000 / 15,000` configured steps verified (`60%`).

<img src="https://geps.dev/progress/60?dangerColor=111827&warningColor=111827&successColor=111827" alt="Training progress 60%"/>

| Hyperparameter | Value |
| :--- | :--- |
| Objective | Next-token prediction (cross-entropy) |
| Optimizer | `AdamW` (`lr = 3e-4`, `weight_decay = 0.01`) |
| Batch / Sequence | `8` / `256` |
| Gradient Clipping | `1.0` |
| Dataset Pipeline | TinyStories (`dataset.py`) |
| Hardware | CPU |
| Checkpointing | Model weights, optimizer state, and step recovery |

<sub>Completion of the 15,000-step target, final validation loss, perplexity, and quantitative benchmarks have not yet been recorded.</sub>

---

## Quick Start

```bash
git clone [https://github.com/Yogesh-w7/BaronGPT.git](https://github.com/Yogesh-w7/BaronGPT.git)
cd BaronGPT
pip install torch tokenizers datasets gradio
```

```bash
python dataset.py           # Prepare dataset
python train_tokenizer.py   # Train Byte-Level BPE tokenizer (16K)
python train.py             # Train model (AdamW + checkpoints)
python generate.py          # Generate text (Temperature + Top-K)
python chat.py              # Start multi-turn chat interface
```

<details>
<summary><b>Repository Structure</b></summary>
<br/>

```text
BaronGPT/
├── gpt_cpu.py            # Decoder-only Transformer (CPU)
├── dataset.py            # TinyStories dataset preparation
├── dataloader_cpu.py     # Sequential batch loader
├── train_tokenizer.py    # Byte-Level BPE tokenizer training
├── train.py              # Training loop
├── checkpoint.py         # Save, load, and resume state
├── generate.py           # Autoregressive sampling
├── chat.py               # Conversational interface
├── clean_chat.py         # Chat output cleanup
├── make_chat_only.py     # Chat-only conversion script
├── tokenizer.json        # Trained tokenizer config
├── requirements.txt      # Dependencies
└── .gitignore            # Excludes datasets & checkpoints
```

</details>

---

## Roadmap

| Done | Next |
| :--- | :--- |
| `[x]` Decoder-only Transformer in PyTorch | `[ ]` Complete `15,000` training steps |
| `[x]` Causal attention, `RMSNorm`, `GELU`, weight tying | `[ ]` Validation loss & perplexity evaluation |
| `[x]` Custom `16K` Byte-Level BPE tokenizer | `[ ]` KV caching for faster CPU inference |
| `[x]` Checkpoint recovery & resumption | `[ ]` LR scheduling & sampling experiments |
| `[x]` Text generation & chat scripts | `[ ]` Instruction / chat fine-tuning |
| `[x]` Live Gradio Space on Hugging Face | `[ ]` Refined conversational interface |

<sub>BaronGPT is an independent educational project—intended for experimentation rather than production assistant use.</sub>

---

<div align="center">

**Yogesh Waghmare** · Computer Science Engineering Graduate

[GitHub](https://github.com/Yogesh-w7)  · 
[Live Demo](https://huggingface.co/spaces/wyogesh009/barongpt-demo)  · 
[Repository](https://github.com/Yogesh-w7/BaronGPT)

<br/>

<sub><a href="#barongpt">↑ Back to top</a></sub>

</div>
