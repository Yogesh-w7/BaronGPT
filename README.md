<div align="center">

<!-- Header Banner -->
<img width="100%" src="https://capsule-render.vercel.app/api?section=header&type=waving&color=0:0B1120,50:1E1B4B,100:4338CA&height=230&text=BaronGPT&fontSize=70&fontColor=FFFFFF&fontAlignY=37&animation=fadeIn&desc=Decoder-Only%20Transformer%20Language%20Model%20Built%20from%20Scratch%20in%20PyTorch&descSize=16&descAlignY=63&descColor=CBD5E1" alt="BaronGPT Banner"/>

<!-- Animated Subtitle -->
<a href="https://github.com/Yogesh-w7/BaronGPT">
  <img src="https://readme-typing-svg.demolab.com?center=true&vCenter=true&font=JetBrains+Mono&weight=600&size=15&duration=2600&pause=900&color=818CF8&width=700&lines=Causal+Multi-Head+Self-Attention+from+First+Principles;Custom+Byte-Level+BPE+Tokenizer+%E2%80%A2+16%2C000+Vocabulary;7.31M+Params+%E2%80%A2+RMSNorm+%E2%80%A2+GELU+%E2%80%A2+Tied+Embeddings;Interactive+Autoregressive+Demo+on+Hugging+Face+Spaces" alt="BaronGPT Highlights"/>
</a>

<br/><br/>

<!-- Primary Action Buttons -->
<p>
  <a href="https://huggingface.co/spaces/wyogesh009/barongpt-demo">
    <img src="https://img.shields.io/badge/TRY_LIVE_DEMO-Hugging_Face_Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=0B1120" alt="Try Live Demo"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT">
    <img src="https://img.shields.io/badge/VIEW_SOURCE-GitHub_Repo-0F172A?style=for-the-badge&logo=github&logoColor=FFFFFF" alt="View Source"/>
  </a>
  <a href="#quick-start">
    <img src="https://img.shields.io/badge/QUICK_START-Run_Locally-4F46E5?style=for-the-badge&logo=python&logoColor=FFFFFF" alt="Quick Start"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT/issues">
    <img src="https://img.shields.io/badge/FEEDBACK-Open_Issue-059669?style=for-the-badge&logo=github&logoColor=FFFFFF" alt="Open Issue"/>
  </a>
</p>

<!-- Live GitHub Repository Stats -->
<p>
  <a href="https://github.com/Yogesh-w7/BaronGPT/stargazers">
    <img src="https://img.shields.io/github/stars/Yogesh-w7/BaronGPT?style=flat-square&color=F59E0B&labelColor=0F172A&label=Stars" alt="Stars"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT/network/members">
    <img src="https://img.shields.io/github/forks/Yogesh-w7/BaronGPT?style=flat-square&color=0EA5E9&labelColor=0F172A&label=Forks" alt="Forks"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT/watchers">
    <img src="https://img.shields.io/github/watchers/Yogesh-w7/BaronGPT?style=flat-square&color=10B981&labelColor=0F172A&label=Watchers" alt="Watchers"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT/issues">
    <img src="https://img.shields.io/github/issues/Yogesh-w7/BaronGPT?style=flat-square&color=6366F1&labelColor=0F172A&label=Issues" alt="Issues"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT/commits/main">
    <img src="https://img.shields.io/github/last-commit/Yogesh-w7/BaronGPT?style=flat-square&color=8B5CF6&labelColor=0F172A&label=Last%20Commit" alt="Last Commit"/>
  </a>
  <img src="https://img.shields.io/github/repo-size/Yogesh-w7/BaronGPT?style=flat-square&color=64748B&labelColor=0F172A&label=Size" alt="Repo Size"/>
</p>

<!-- Core Model Spec Badges -->
<p>
  <img src="https://img.shields.io/badge/Params-7.31M-4F46E5?style=flat-square&labelColor=1E293B" alt="7.31M Params"/>
  <img src="https://img.shields.io/badge/Layers-4_Blocks-4F46E5?style=flat-square&labelColor=1E293B" alt="4 Blocks"/>
  <img src="https://img.shields.io/badge/Heads-4_Attention-4F46E5?style=flat-square&labelColor=1E293B" alt="4 Heads"/>
  <img src="https://img.shields.io/badge/Embed_Dim-256-0284C7?style=flat-square&labelColor=1E293B" alt="256 Dim"/>
  <img src="https://img.shields.io/badge/Vocab-16%2C000_BPE-0D9488?style=flat-square&labelColor=1E293B" alt="16K Vocab"/>
  <img src="https://img.shields.io/badge/Context-256_Tokens-059669?style=flat-square&labelColor=1E293B" alt="256 Context"/>
</p>

<!-- Interactive Pill Navigation Bar -->
<p>
  <a href="#overview"><img src="https://img.shields.io/badge/Overview-1E293B?style=flat-square" alt="Overview"/></a>
  <a href="#live-demo"><img src="https://img.shields.io/badge/Live_Demo-1E293B?style=flat-square" alt="Live Demo"/></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Architecture-1E293B?style=flat-square" alt="Architecture"/></a>
  <a href="#training"><img src="https://img.shields.io/badge/Training-1E293B?style=flat-square" alt="Training"/></a>
  <a href="#modules"><img src="https://img.shields.io/badge/Modules-1E293B?style=flat-square" alt="Modules"/></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick_Start-1E293B?style=flat-square" alt="Quick Start"/></a>
  <a href="#roadmap"><img src="https://img.shields.io/badge/Roadmap-1E293B?style=flat-square" alt="Roadmap"/></a>
</p>

</div>

---

## Overview

**BaronGPT** is a lightweight, decoder-only Transformer language model built completely from scratch in **PyTorch**. No pretrained weights, no black-box modeling wrappers—every stage from Byte-Level BPE tokenization to autoregressive sampling and Gradio deployment is written explicitly for learning and experimentation.

<div align="center">

| Architecture | Attention | Feed-Forward |
| :--- | :--- | :--- |
| **Decoder-Only GPT (`7.31M`)**<br/>4 Transformer blocks, `256` embedding dim, learned positional embeddings, weight-tied LM head. | **Causal Multi-Head (`4` heads)**<br/>Upper-triangular masking ensures tokens attend only to past positions and themselves (`64` head dim). | **Pre-Norm `RMSNorm` + `GELU`**<br/>`256 → 1024 → 256` expansion with residual connections and `0.1` training dropout. |

| Tokenizer | Training Pipeline | Inference & Demo |
| :--- | :--- | :--- |
| **Byte-Level BPE (`16,000` vocab)**<br/>Trained via Hugging Face Tokenizers with special control and chat role tokens. | **AdamW + Checkpoint Recovery**<br/>Next-token cross-entropy loss with saved weights, optimizer state, and step resumption. | **Temperature + Top-K Sampling**<br/>CLI generation, multi-turn chat scripts, and a live Hugging Face Space powered by Gradio. |

</div>

---

## Live Demo

Test **BaronGPT** interactively in your browser—no local setup or GPU required.

<div align="center">

<p>
  <a href="https://huggingface.co/spaces/wyogesh009/barongpt-demo">
    <img src="https://img.shields.io/badge/LAUNCH_INTERACTIVE_DEMO-wyogesh009%2Fbarongpt--demo-FFD21E?style=for-the-badge&logo=huggingface&logoColor=0B1120" alt="Launch Interactive Demo"/>
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Demo_Status-Live-10B981?style=flat-square&labelColor=0F172A" alt="Demo Live"/>
  <img src="https://img.shields.io/badge/Interface-Gradio-FF7C00?style=flat-square&labelColor=0F172A&logo=gradio&logoColor=white" alt="Gradio"/>
  <img src="https://img.shields.io/badge/Hardware-CPU_Friendly-64748B?style=flat-square&labelColor=0F172A" alt="CPU Friendly"/>
</p>

</div>

### Sample Generation Results

*Unedited outputs captured directly from the text-generation interface:*

<details open>
<summary><b>Example 1 — Story Generation</b>   <img src="https://img.shields.io/badge/UNEDITED-4F46E5?style=flat-square" alt="Unedited"/> <code>"Once upon a time..."</code></summary>

<br/>

| Prompt | Generated Output |
| :--- | :--- |
| `Once upon a time...` | `Once upon a time... Once upon a time there was a little girl named Lily. She had a toy box that she did not like to draw and find things outside. One day, she decided to draw about her toy box. She drew a big rainbow in her room and decided to draw it all over it. But her mom was still and told her that it was not a toy. Lily tried and tried to fold it.` |

</details>

<details>
<summary><b>Example 2 — Text Continuation</b>   <img src="https://img.shields.io/badge/UNEDITED-0284C7?style=flat-square" alt="Unedited"/> <code>"The is small tree in forest"</code></summary>

<br/>

| Prompt | Generated Output |
| :--- | :--- |
| `The is small tree in forest` | `The is small tree in forest One day, a little boy was walking by. He saw the big red apple on the ground. The little boy had scared, so he decided to ask the rabbit for help to help.` |

</details>

> **Transparency Note:** Grammar, coherence, and repetition can be inconsistent due to the compact model size (`7.31M` parameters) and current checkpoint progress (`9,000` steps).

---

## Architecture

```mermaid
flowchart LR
    classDef io fill:#0B1120,stroke:#475569,color:#F8FAFC,stroke-width:1.5px;
    classDef emb fill:#1E3A8A,stroke:#60A5FA,color:#EFF6FF,stroke-width:1.5px;
    classDef blk fill:#312E81,stroke:#818CF8,color:#EEF2FF,stroke-width:1.5px;
    classDef out fill:#064E3B,stroke:#34D399,color:#ECFDF5,stroke-width:1.5px;

    subgraph IN["1. Input Pipeline"]
        direction TB
        A["Input Text"]:::io --> B["Byte-Level BPE\n16,000 Vocab"]:::emb
        B --> C["Token + Learned Pos\nEmbeddings (dim=256)"]:::emb
    end

    subgraph DEC["2. Decoder Stack (×4 Blocks)"]
        direction TB
        D["RMSNorm"]:::blk --> E["Causal Multi-Head\nSelf-Attention (4×64)"]:::blk
        E --> F["+ Residual"]:::blk
        F --> G["RMSNorm"]:::blk
        G --> H["GELU FFN\n256 → 1024 → 256"]:::blk
        H --> I["+ Residual"]:::blk
    end

    subgraph HEAD["3. Output & Decoding"]
        direction TB
        J["Final RMSNorm"]:::out --> K["Linear LM Head\n(Weight-Tied)"]:::out
        K --> L["Temperature + Top-K\nSampling"]:::out
        L --> M["Generated Token"]:::io
    end

    IN --> DEC --> HEAD
```

<details>
<summary><b>1. Interactive Tensor Shape Trace</b>   <code>B = batch, T ≤ 256</code></summary>

<br/>

| Stage | Operation | Output Tensor Shape |
| :--- | :--- | :--- |
| Input | Tokenized prompt IDs | `[B, T]` |
| Embeddings | Token + Learned positional embedding | `[B, T, 256]` |
| Attention QKV | Split across `4` heads (`64` dim each) | `[B, 4, T, 64]` |
| Causal Attention | Masked scaled dot-product + projection | `[B, T, 256]` |
| Feed-Forward | Linear expand → `GELU` → Linear project | `[B, T, 1024] → [B, T, 256]` |
| Final Norm | `RMSNorm` after 4th Transformer block | `[B, T, 256]` |
| LM Head | Weight-tied vocabulary logits | `[B, T, 16000]` |

</details>

<details>
<summary><b>2. Full Hyperparameter & Model Spec Table</b></summary>

<br/>

| Parameter | Configuration |
| :--- | :--- |
| Model Type | Decoder-only Transformer |
| Total Parameters | `7,309,568` (`7.31M`) |
| Transformer Blocks | `4` |
| Attention Heads | `4` |
| Embedding Dimension | `256` |
| Head Dimension | `64` |
| Feed-Forward Dimension | `1,024` |
| Vocabulary Size | `16,000` |
| Maximum Context Length | `256` tokens |
| Normalization | `RMSNorm` (pre-norm) |
| Activation Function | `GELU` |
| Positional Embeddings | Learned |
| Weight Tying | Enabled (`embed_tokens` ↔ `lm_head`) |
| Dropout | `0.1` (during training) |

</details>

<details>
<summary><b>3. Custom Tokenizer Special Tokens</b></summary>

<br/>

<p>
  <img src="https://img.shields.io/badge/%5BPAD%5D-0F172A?style=flat-square" alt="PAD"/>
  <img src="https://img.shields.io/badge/%5BUNK%5D-0F172A?style=flat-square" alt="UNK"/>
  <img src="https://img.shields.io/badge/%5BBOS%5D-1E3A8A?style=flat-square" alt="BOS"/>
  <img src="https://img.shields.io/badge/%5BEOS%5D-1E3A8A?style=flat-square" alt="EOS"/>
  <img src="https://img.shields.io/badge/%3C%7Csystem%7C%3E-312E81?style=flat-square" alt="system"/>
  <img src="https://img.shields.io/badge/%3C%7Cuser%7C%3E-4F46E5?style=flat-square" alt="user"/>
  <img src="https://img.shields.io/badge/%3C%7Cassistant%7C%3E-065F46?style=flat-square" alt="assistant"/>
</p>

Trained using **Hugging Face Tokenizers** with Byte-Level BPE at a `16,000`-token vocabulary.

</details>

---

## Training

<div align="center">

<p>
  <img src="https://geps.dev/progress/60?dangerColor=ef4444&warningColor=f59e0b&successColor=10b981" alt="60% Training Progress"/>
  <br/>
  <strong>Verified Checkpoint: <code>9,000 / 15,000</code> configured steps (60%)</strong>
</p>

<p>
  <img src="https://img.shields.io/badge/Optimizer-AdamW-312E81?style=flat-square&labelColor=0F172A" alt="AdamW"/>
  <img src="https://img.shields.io/badge/LR-3e--4-4F46E5?style=flat-square&labelColor=0F172A" alt="LR 3e-4"/>
  <img src="https://img.shields.io/badge/Batch_Size-8-0284C7?style=flat-square&labelColor=0F172A" alt="Batch Size 8"/>
  <img src="https://img.shields.io/badge/Seq_Len-256-0D9488?style=flat-square&labelColor=0F172A" alt="Seq Len 256"/>
  <img src="https://img.shields.io/badge/Weight_Decay-0.01-475569?style=flat-square&labelColor=0F172A" alt="Weight Decay 0.01"/>
  <img src="https://img.shields.io/badge/Grad_Clip-1.0-64748B?style=flat-square&labelColor=0F172A" alt="Grad Clip 1.0"/>
</p>

</div>

| Component | Configuration | Status |
| :--- | :--- | :---: |
| Training Objective | Next-token prediction (cross-entropy loss) | <img src="https://img.shields.io/badge/Implemented-10B981?style=flat-square" alt="Implemented"/> |
| Dataset Script | TinyStories (`dataset.py`) | <img src="https://img.shields.io/badge/Implemented-10B981?style=flat-square" alt="Implemented"/> |
| Compute Pipeline | CPU-compatible training loop | <img src="https://img.shields.io/badge/Implemented-10B981?style=flat-square" alt="Implemented"/> |
| Checkpoint Recovery | Weights, optimizer state, and step resumption | <img src="https://img.shields.io/badge/Implemented-10B981?style=flat-square" alt="Implemented"/> |
| Full Target Run | `15,000` configured steps (`9,000` verified) | <img src="https://img.shields.io/badge/In_Progress-F59E0B?style=flat-square" alt="In Progress"/> |
| Evaluation Metrics | Final validation loss, perplexity & benchmarks | <img src="https://img.shields.io/badge/Pending-64748B?style=flat-square" alt="Pending"/> |

> **Transparency Note:** Completion of the full **15,000-step** target, final validation loss, perplexity, and quantitative benchmarks have not yet been established.

---

## Modules

<details>
<summary><b>Browse Repository Structure & File Roles</b></summary>

<br/>

```text
BaronGPT/
├── gpt_cpu.py            # Custom decoder-only Transformer (CPU)
├── dataset.py            # TinyStories dataset preparation
├── dataloader_cpu.py     # Batching & sequential next-token loader
├── train_tokenizer.py    # Byte-Level BPE tokenizer training (16K vocab)
├── train.py              # Training loop (AdamW, clipping, cross-entropy)
├── checkpoint.py         # Checkpoint saving, loading & resumption
├── generate.py           # Autoregressive generation (Temp + Top-K)
├── chat.py               # Multi-turn conversational interface
├── clean_chat.py         # Chat formatting / cleanup helper
├── make_chat_only.py     # Chat-only conversion script
├── tokenizer.json        # Trained tokenizer config
├── requirements.txt      # Dependencies
├── README.md             # Documentation
└── .gitignore            # Excludes datasets & model checkpoints
```

*Large datasets and trained checkpoints are excluded from GitHub to keep the repository lightweight.*

</details>

### Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Core ML** | <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/> <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/> |
| **Data & Tokenization** | <img src="https://img.shields.io/badge/HF_Tokenizers-FFD21E?style=flat-square&logo=huggingface&logoColor=0B1120" alt="HF Tokenizers"/> <img src="https://img.shields.io/badge/HF_Datasets-FFD21E?style=flat-square&logo=huggingface&logoColor=0B1120" alt="HF Datasets"/> |
| **UI & Deployment** | <img src="https://img.shields.io/badge/Gradio-FF7C00?style=flat-square&logo=gradio&logoColor=white" alt="Gradio"/> <img src="https://img.shields.io/badge/HF_Spaces-0B1120?style=flat-square&logo=huggingface&logoColor=FFD21E" alt="HF Spaces"/> |

---

## Quick Start

```bash
git clone [https://github.com/Yogesh-w7/BaronGPT.git](https://github.com/Yogesh-w7/BaronGPT.git)
cd BaronGPT
pip install torch tokenizers datasets gradio
```

Run the pipeline end-to-end:

```bash
python dataset.py           # 1. Prepare dataset
python train_tokenizer.py   # 2. Train Byte-Level BPE tokenizer (16K vocab)
python train.py             # 3. Train BaronGPT (AdamW + checkpoints)
python generate.py          # 4. Generate text (Temperature + Top-K)
python chat.py              # 5. Start conversational experiment interface
```

> Training and inference require the local dataset, `tokenizer.json`, and checkpoint files along with suitable compute resources.

---

## Roadmap

| Completed | Planned |
| :--- | :--- |
| - [x] Decoder-only Transformer in PyTorch | - [ ] Complete full `15,000`-step training run |
| - [x] Causal multi-head attention, `RMSNorm`, `GELU` | - [ ] Add validation loss & perplexity evaluation |
| - [x] Tied input-output embeddings | - [ ] Add quantitative generation benchmarks |
| - [x] Byte-Level BPE tokenizer (`16K` vocab) | - [ ] Implement **KV caching** for faster CPU inference |
| - [x] Checkpoint saving & resumption | - [ ] Add LR scheduling & sampling improvements |
| - [x] Autoregressive Temp + Top-K generation | - [ ] Instruction & chat fine-tuning |
| - [x] Public Gradio Space on Hugging Face | - [ ] Upgrade the interactive chat interface |

<details>
<summary><b>Known Limitations & Learning Outcomes</b></summary>

<br/>

**Limitations**
- Small capacity (`7.31M` params) and `256`-token context window constrain fluency and long-range coherence.
- Grammar errors, repetition, and inconsistency occur in generated text.
- Conversational instruction-following requires further fine-tuning.
- Intended as an educational experiment, not a production general-purpose assistant.

**Key Learning Outcomes**
- Deep hands-on understanding of GPT-style Transformer internals and causal attention.
- Custom Byte-Level BPE tokenizer design and dataset preparation.
- Next-token prediction training, checkpoint recovery, and autoregressive sampling.
- End-to-end deployment with Gradio and Hugging Face Spaces.

</details>

---

## Author

<div align="center">

### **Yogesh Waghmare**
*Computer Science Engineering Graduate*

<p>
  <a href="https://github.com/Yogesh-w7">
    <img src="https://img.shields.io/badge/GitHub-Yogesh--w7-0F172A?style=for-the-badge&logo=github&logoColor=FFFFFF" alt="GitHub"/>
  </a>
  <a href="https://huggingface.co/spaces/wyogesh009/barongpt-demo">
    <img src="https://img.shields.io/badge/Hugging_Face-barongpt--demo-FFD21E?style=for-the-badge&logo=huggingface&logoColor=0B1120" alt="Hugging Face"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT">
    <img src="https://img.shields.io/badge/Repository-BaronGPT-4F46E5?style=for-the-badge&logo=git&logoColor=FFFFFF" alt="Repository"/>
  </a>
</p>

<br/>

<sub>BaronGPT is an independent educational project built to explore the foundations of GPT-style language models from scratch using PyTorch.</sub>

<br/><br/>

<a href="#barongpt">
  <img src="https://img.shields.io/badge/Back_to_Top-↑-1E293B?style=flat-square" alt="Back to Top"/>
</a>

<!-- Footer Wave -->
<img width="100%" src="https://capsule-render.vercel.app/api?section=footer&type=waving&color=0:0B1120,50:1E1B4B,100:4338CA&height=110" alt="Footer"/>

</div>
