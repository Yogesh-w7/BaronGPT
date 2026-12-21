<div align="center">

<!-- Header Banner -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:1E293B,100:312E81&height=210§ion=header&text=BaronGPT&fontSize=64&fontColor=FFFFFF&fontAlignY=38&desc=Decoder-Only%20Transformer%20Language%20Model%20Built%20from%20Scratch%20in%20PyTorch&descSize=16&descAlignY=62&descColor=CBD5E1" alt="BaronGPT Banner"/>

<!-- Animated Subtitle -->
<a href="https://github.com/Yogesh-w7/BaronGPT">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=500&size=15&duration=2800&pause=1000&color=6366F1¢er=true&vCenter=true&width=640&lines=Causal+Multi-Head+Self-Attention+from+First+Principles;Custom+Byte-Level+BPE+Tokenizer+(16%2C000+Vocab);7.31M+Parameters+%7C+RMSNorm+%7C+GELU+%7C+Weight+Tying;Live+Autoregressive+Demo+on+Hugging+Face+Spaces" alt="BaronGPT Highlights"/>
</a>

<br/><br/>

<!-- Primary Action Buttons -->
<p>
  <a href="https://huggingface.co/spaces/wyogesh009/barongpt-demo">
    <img src="https://img.shields.io/badge/LIVE_DEMO-Hugging_Face_Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=0F172A" alt="Live Demo"/>
  </a>
   
  <a href="https://github.com/Yogesh-w7/BaronGPT">
    <img src="https://img.shields.io/badge/SOURCE_CODE-GitHub_Repository-0F172A?style=for-the-badge&logo=github&logoColor=FFFFFF" alt="Source Code"/>
  </a>
   
  <a href="#quick-start">
    <img src="https://img.shields.io/badge/GET_STARTED-Run_Locally-4F46E5?style=for-the-badge&logo=python&logoColor=FFFFFF" alt="Get Started"/>
  </a>
</p>

<!-- Dynamic GitHub Repo Badges -->
<p>
  <a href="https://github.com/Yogesh-w7/BaronGPT/stargazers">
    <img src="https://img.shields.io/github/stars/Yogesh-w7/BaronGPT?style=flat-square&color=F59E0B&label=Stars" alt="GitHub Stars"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT/network/members">
    <img src="https://img.shields.io/github/forks/Yogesh-w7/BaronGPT?style=flat-square&color=0EA5E9&label=Forks" alt="GitHub Forks"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT/issues">
    <img src="https://img.shields.io/github/issues/Yogesh-w7/BaronGPT?style=flat-square&color=10B981&label=Issues" alt="GitHub Issues"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT/commits/main">
    <img src="https://img.shields.io/github/last-commit/Yogesh-w7/BaronGPT?style=flat-square&color=6366F1&label=Last%20Commit" alt="Last Commit"/>
  </a>
  <img src="https://img.shields.io/github/repo-size/Yogesh-w7/BaronGPT?style=flat-square&color=64748B&label=Repo%20Size" alt="Repo Size"/>
</p>

<!-- Model Specification Badges -->
<p>
  <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Params-7.31M-312E81?style=flat-square" alt="7.31M Params"/>
  <img src="https://img.shields.io/badge/Tokenizer-Byte--Level%20BPE%20(16K)-0284C7?style=flat-square" alt="16K BPE Tokenizer"/>
  <img src="https://img.shields.io/badge/Context-256%20Tokens-0D9488?style=flat-square" alt="256 Context"/>
  <img src="https://img.shields.io/badge/Training-CPU%20Compatible-475569?style=flat-square" alt="CPU Compatible"/>
</p>

<!-- Quick Navigation -->
<p>
  <a href="#overview">Overview</a>  | 
  <a href="#live-demo">Live Demo</a>  | 
  <a href="#architecture">Architecture</a>  | 
  <a href="#training">Training</a>  | 
  <a href="#quick-start">Quick Start</a>  | 
  <a href="#roadmap">Roadmap</a>  | 
  <a href="#author">Author</a>
</p>

</div>

---

## Overview

**BaronGPT** is an educational, lightweight decoder-only Transformer language model engineered from scratch using **PyTorch**. Rather than wrapping pretrained weights or high-level modeling libraries, it implements the core internals of GPT-style architectures directly:

- **Causal multi-head self-attention** with upper-triangular masking
- **Learned token & positional embeddings** with weight tying on the LM head
- **Pre-norm Transformer blocks** using `RMSNorm`, residual pathways, and `GELU` feed-forward networks
- **Custom Byte-Level BPE tokenizer** trained specifically for the project (`16,000` vocab)
- **End-to-end training & inference pipeline** covering dataset preparation, AdamW optimization, checkpoint recovery, sampling, and Gradio deployment

<br/>

<div align="center">

| Parameters | Layers / Heads | Embedding Dim | Context Window | Vocabulary | Verified Steps |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`7.31M`** | **`4` / `4`** | **`256`** | **`256` tokens** | **`16,000`** | **`9,000 / 15,000`** |

</div>

---

## Live Demo

An interactive browser demo is hosted on Hugging Face Spaces with Gradio—no local setup or GPU required.

<p align="center">
  <a href="https://huggingface.co/spaces/wyogesh009/barongpt-demo">
    <img src="https://img.shields.io/badge/Launch_BaronGPT_Space-wyogesh009%2Fbarongpt--demo-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000000" alt="Launch BaronGPT Space"/>
  </a>
</p>

### Sample Outputs

Unedited outputs from the text-generation interface demonstrating autoregressive next-token continuation:

<details open>
<summary><b>Example 1 — Story Generation</b>  <code>prompt: "Once upon a time..."</code></summary>

<br/>

**Prompt**
```text
Once upon a time...
```

**Model Output**
```text
Once upon a time... Once upon a time there was a little girl named Lily.
She had a toy box that she did not like to draw and find things outside.
One day, she decided to draw about her toy box. She drew a big rainbow
in her room and decided to draw it all over it. But her mom was still
and told her that it was not a toy. Lily tried and tried to fold it.
```

</details>

<details>
<summary><b>Example 2 — Text Continuation</b>  <code>prompt: "The is small tree in forest"</code></summary>

<br/>

**Prompt**
```text
The is small tree in forest
```

**Model Output**
```text
The is small tree in forest One day, a little boy was walking by.
He saw the big red apple on the ground. The little boy had scared,
so he decided to ask the rabbit for help to help.
```

</details>

> **Note:** Grammar, coherence, and repetition can be inconsistent due to the compact parameter budget (`7.31M`) and current checkpoint progress (`9,000` steps).

---

## Architecture

A modular decoder-only Transformer with pre-layer `RMSNorm`, causal self-attention, `GELU` feed-forward layers, and tied input/output embeddings.

```mermaid
flowchart LR
    classDef io fill:#0F172A,stroke:#334155,color:#F8FAFC,stroke-width:1.5px;
    classDef emb fill:#1E3A8A,stroke:#3B82F6,color:#EFF6FF,stroke-width:1.5px;
    classDef block fill:#312E81,stroke:#6366F1,color:#EEF2FF,stroke-width:1.5px;
    classDef head fill:#064E3B,stroke:#10B981,color:#ECFDF5,stroke-width:1.5px;

    subgraph Input["Input Pipeline"]
        direction TB
        T["Raw Text"]:::io --> TOK["Byte-Level BPE\n(16,000 Vocab)"]:::emb
        TOK --> EMB["Token + Learned Pos\nEmbeddings (dim=256)"]:::emb
    end

    subgraph Decoder["Decoder Stack (×4 Layers)"]
        direction TB
        LN1["RMSNorm"]:::block --> ATT["Causal Multi-Head\nSelf-Attention (4 heads)"]:::block
        ATT --> RES1["+ Residual"]:::block
        RES1 --> LN2["RMSNorm"]:::block
        LN2 --> FFN["GELU FFN\n(256 → 1024 → 256)"]:::block
        FFN --> RES2["+ Residual"]:::block
    end

    subgraph Output["LM Head & Sampling"]
        direction TB
        FLN["Final RMSNorm"]:::head --> LMH["Linear Head\n(Weight-Tied)"]:::head
        LMH --> SAMP["Temperature + Top-K\nSampling"]:::head
        SAMP --> OUT["Next Token"]:::io
    end

    Input --> Decoder --> Output
```

<details>
<summary><b>Inspect Full Model Specifications & Layer Breakdown</b></summary>

<br/>

| Component | Configuration |
| :--- | :--- |
| Architecture Type | Decoder-only Transformer |
| Total Parameters | `7,309,568` (`7.31M`) |
| Transformer Layers | `4` |
| Attention Heads | `4` (`64` head dim) |
| Model / Embedding Dim | `256` |
| Feed-Forward Hidden Dim | `1,024` (`4×` expansion) |
| Vocabulary Size | `16,000` (Byte-Level BPE) |
| Max Context Length | `256` tokens |
| Normalization | `RMSNorm` (pre-norm) |
| Activation | `GELU` |
| Positional Encoding | Learned Positional Embeddings |
| Weight Tying | Enabled (token embedding ↔ LM head) |
| Regularization | Dropout `0.1` (training only) |

**Special Tokenizer Tokens:**
`[PAD]` · `[UNK]` · `[BOS]` · `[EOS]` · `<|system|>` · `<|user|>` · `<|assistant|>`

</details>

---

## Training

<p align="left">
  <img src="https://geps.dev/progress/60?dangerColor=ef4444&warningColor=f59e0b&successColor=10b981" alt="Training Progress 60%"/>
    <strong>9,000 / 15,000 configured steps verified (60%)</strong>
</p>

| Hyperparameter | Value | Notes |
| :--- | :--- | :--- |
| Objective | Next-Token Prediction | Cross-Entropy Loss |
| Optimizer | `AdamW` | `lr = 3e-4`, `weight_decay = 0.01` |
| Batch Size | `8` | CPU-compatible pipeline |
| Sequence Length | `256` | Matches max context window |
| Gradient Clipping | `1.0` | Stabilizes updates |
| Dataset Pipeline | TinyStories script | Prepared via `dataset.py` |
| Checkpointing | Weights + Optimizer + Step | Supports exact training resumption |

> **Evaluation Status:** The verified checkpoint sits at **9,000 steps**; reaching the configured **15,000-step** target has not yet been confirmed. Final validation loss, perplexity, and quantitative benchmarks are pending.

---

## Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Hugging_Face_Tokenizers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000000" alt="HF Tokenizers"/>
  <img src="https://img.shields.io/badge/Hugging_Face_Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000000" alt="HF Datasets"/>
  <img src="https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio"/>
  <img src="https://img.shields.io/badge/HF_Spaces-0F172A?style=for-the-badge&logo=huggingface&logoColor=FFD21E" alt="HF Spaces"/>
</p>

---

## Core Modules & Repository Structure

<details>
<summary><b>Browse Project Structure & Module Roles</b></summary>

<br/>

```text
BaronGPT/
├── gpt_cpu.py            # Custom decoder-only Transformer architecture (CPU)
├── dataset.py            # TinyStories dataset preparation pipeline
├── dataloader_cpu.py     # Batching and sequential next-token data loader
├── train_tokenizer.py    # Byte-Level BPE tokenizer training (16K vocabulary)
├── train.py              # Training loop (AdamW, gradient clipping, cross-entropy)
├── checkpoint.py         # Checkpoint saving, loading, and state recovery
├── generate.py           # Autoregressive generation (Temperature & Top-K sampling)
├── chat.py               # Multi-turn conversational experiment interface
├── clean_chat.py         # Chat formatting and output cleanup utility
├── make_chat_only.py     # Chat-only conversion script
├── tokenizer.json        # Saved custom tokenizer configuration
├── requirements.txt      # Dependency specification
├── README.md             # Documentation
└── .gitignore            # Excludes large datasets and checkpoints
```

> Large datasets and model checkpoints are intentionally excluded via `.gitignore` to keep the repository lightweight.

</details>

<details>
<summary><b>Feature Implementation Matrix</b></summary>

<br/>

| Module / Capability | Status |
| :--- | :---: |
| Custom Decoder-Only Transformer | Implemented |
| Byte-Level BPE Tokenizer (`16,000` vocab) | Implemented |
| Checkpoint Saving & Recovery | Implemented |
| CPU-Compatible Training Loop | Implemented |
| Autoregressive Text Generation (`Temp` + `Top-K`) | Implemented |
| Conversational Experiment Interface | Implemented |
| Interactive Hugging Face Demo (Gradio) | Live |
| Validation Loss & Perplexity Tracking | Pending |

</details>

---

## Quick Start

### 1. Clone & Install

```bash
git clone [https://github.com/Yogesh-w7/BaronGPT.git](https://github.com/Yogesh-w7/BaronGPT.git)
cd BaronGPT
pip install torch tokenizers datasets gradio
```

### 2. Run the Workflow

| Stage | Description | Command |
| :---: | :--- | :--- |
| **1** | Prepare dataset | `python dataset.py` |
| **2** | Train Byte-Level BPE tokenizer | `python train_tokenizer.py` |
| **3** | Train BaronGPT model | `python train.py` |
| **4** | Run autoregressive text generation | `python generate.py` |
| **5** | Launch conversational interface | `python chat.py` |

> Training and inference require the local dataset, `tokenizer.json`, and model checkpoint files alongside suitable compute resources.

---

## Roadmap

### Completed
- [x] Decoder-only Transformer built from scratch in PyTorch
- [x] Causal multi-head self-attention, RMSNorm, GELU FFN, and weight tying
- [x] Custom Byte-Level BPE tokenizer (`16,000` tokens) with chat special tokens
- [x] Training pipeline with AdamW, gradient clipping, and checkpoint recovery
- [x] Autoregressive decoding with Temperature and Top-K sampling
- [x] Separate text-generation and conversational scripts
- [x] Public Gradio demo deployed on Hugging Face Spaces

### Planned
- [ ] Complete the full `15,000`-step training target
- [ ] Add validation loss, perplexity, and quantitative evaluation benchmarks
- [ ] Implement **KV caching** to accelerate CPU inference
- [ ] Add learning-rate scheduling and expanded sampling strategies
- [ ] Fine-tune on instruction-following and conversational datasets
- [ ] Upgrade the interactive chat UI

### Known Limitations
- Small parameter count (`7.31M`) and `256`-token context limit output fluency and long-range coherence.
- Not yet instruction-tuned for reliable multi-turn assistant behavior.
- Intended as an educational, experimental implementation rather than a production assistant.

---

## Author

<div align="center">

**Yogesh Waghmare**  
*Computer Science Engineering Graduate*

<p>
  <a href="https://github.com/Yogesh-w7">
    <img src="https://img.shields.io/badge/GitHub-Yogesh--w7-0F172A?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/>
  </a>
   
  <a href="https://huggingface.co/spaces/wyogesh009/barongpt-demo">
    <img src="https://img.shields.io/badge/Hugging_Face-Live_Demo-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000000" alt="Hugging Face"/>
  </a>
   
  <a href="https://github.com/Yogesh-w7/BaronGPT">
    <img src="https://img.shields.io/badge/Project-BaronGPT-4F46E5?style=for-the-badge&logo=git&logoColor=white" alt="BaronGPT Repo"/>
  </a>
</p>

<sub>Built independently to explore the mathematical and engineering foundations of GPT-style language models from scratch.</sub>

<!-- Footer Wave -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:1E293B,100:312E81&height=110§ion=footer" alt="Footer"/>

</div>
