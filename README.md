# ⚡ BaronGPT — Custom GPT-Style Language Model

\<div align="center">

\<img src="[https://capsule-render.vercel.app/api?type=waving&color=0:0B1120,50:312E81,100:6366F1&height=230&section=header&text=BaronGPT&fontSize=75&fontColor=FFFFFF&animation=fadeIn&fontAlignY=38&desc=Built%20From%20Scratch%20Using%20PyTorch&descAlignY=62&descSize=20](https://capsule-render.vercel.app/api?type=waving\&color=0:0B1120,50:312E81,100:6366F1\&height=230\&section=header\&text=BaronGPT\&fontSize=75\&fontColor=FFFFFF\&animation=fadeIn\&fontAlignY=38\&desc=Built%20From%20Scratch%20Using%20PyTorch\&descAlignY=62\&descSize=20)" width="100%"/>

\<img src="[https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=16&pause=1000&color=818CF8&center=true&vCenter=true&width=700&lines=Building+GPT+from+First+Principles;7.31M+Parameter+Decoder-Only+Transformer;Custom+Byte-Level+BPE+Tokenizer;Causal+Multi-Head+Self-Attention;Autoregressive+Text+Generation](https://readme-typing-svg.demolab.com?font=JetBrains+Mono\&weight=600\&size=16\&pause=1000\&color=818CF8\&center=true\&vCenter=true\&width=700\&lines=Building+GPT+from+First+Principles;7.31M+Parameter+Decoder-Only+Transformer;Custom+Byte-Level+BPE+Tokenizer;Causal+Multi-Head+Self-Attention;Autoregressive+Text+Generation)" />

\<br/>

\<a href="[https://huggingface.co/spaces/wyogesh009/barongpt-demo](https://huggingface.co/spaces/wyogesh009/barongpt-demo)">
\<img src="[https://img.shields.io/badge/%F0%9F%9A%80%20TRY%20LIVE%20DEMO-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black](https://img.shields.io/badge/%F0%9F%9A%80%20TRY%20LIVE%20DEMO-Hugging%20Face-FFD21E?style=for-the-badge\&logo=huggingface\&logoColor=black)"/>
\</a>
\<a href="[https://github.com/Yogesh-w7/BaronGPT](https://github.com/Yogesh-w7/BaronGPT)">
\<img src="[https://img.shields.io/badge/%E2%AD%90%20VIEW%20SOURCE-GitHub-181717?style=for-the-badge&logo=github](https://img.shields.io/badge/%E2%AD%90%20VIEW%20SOURCE-GitHub-181717?style=for-the-badge\&logo=github)"/>
\</a>

\<br/>\<br/>



\


\<br/>



\


\</div>

---

## 🧠 What is BaronGPT?

**BaronGPT** is a custom GPT-style language model engineered from scratch using **PyTorch**, implementing the core components of a decoder-only Transformer architecture.

Unlike projects that simply integrate pretrained language models through APIs, BaronGPT implements its own:

- Byte-Level BPE tokenizer.
- Token and positional embeddings.
- Causal multi-head self-attention.
- Transformer decoder blocks.
- RMSNorm and GELU feed-forward networks.
- Autoregressive text generation.
- Training checkpoint and recovery pipeline.

The project explores how GPT-style models process text, learn contextual representations and predict subsequent tokens.

\<div align="center">

### ⚡ Inside the Model

|      7.31M      |        4       |      16K      |       256      |
| :-------------: | :------------: | :-----------: | :------------: |
|    Parameters   | Decoder Blocks |   Vocabulary  | Context Length |
|      **4**      |     **64**     |    **1024**   |     **9K**     |
| Attention Heads | Head Dimension | FFN Dimension | Verified Steps |

\</div>

---

## 🚀 Interactive Live Demo

\<div align="center">

\<a href="[https://huggingface.co/spaces/wyogesh009/barongpt-demo](https://huggingface.co/spaces/wyogesh009/barongpt-demo)">
\<img src="[https://img.shields.io/badge/OPEN%20BARONGPT%20PLAYGROUND-Click%20to%20Generate%20Text-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black](https://img.shields.io/badge/OPEN%20BARONGPT%20PLAYGROUND-Click%20to%20Generate%20Text-FFD21E?style=for-the-badge\&logo=huggingface\&logoColor=black)"/>
\</a>

**Experiment with autoregressive text generation directly in your browser.**

No local installation required.

\</div>

### Try These Prompts

\<details>
\<summary>📖 Story Generation\</summary>

**Prompt:**

```text
Once upon a time...
```

**Actual generated output:**

```text
Once upon a time there was a little girl named Lily.
She had a toy box that she did not like to draw and
find things outside. One day, she decided to draw
about her toy box. She drew a big rainbow in her room
and decided to draw it all over it.
```

\</details>

\<details>
\<summary>🌳 Text Continuation\</summary>

**Prompt:**

```text
The is small tree in forest
```

**Actual generated output:**

```text
The is small tree in forest One day, a little boy
was walking by. He saw the big red apple on the
ground. The little boy had scared, so he decided
to ask the rabbit for help to help.
```

\</details>

> **Honest evaluation:** These are actual sample outputs, not curated demonstrations of high-quality language generation. Grammar, repetition and coherence remain limitations of the current compact model and training checkpoint.

---

## 📊 Model Specifications

\<div align="center">

| Specification          | Configuration            |
| :--------------------- | :----------------------- |
| Architecture           | Decoder-Only Transformer |
| Framework              | PyTorch                  |
| Total Parameters       | 7,309,568 (7.31M)        |
| Decoder Blocks         | 4                        |
| Attention Heads        | 4                        |
| Embedding Dimension    | 256                      |
| Head Dimension         | 64                       |
| Feed-Forward Dimension | 1,024                    |
| Vocabulary Size        | 16,000                   |
| Context Length         | 256 Tokens               |
| Normalization          | RMSNorm                  |
| Activation             | GELU                     |
| Positional Encoding    | Learned                  |
| Embedding Weight Tying | Enabled                  |
| Dropout                | 0.1 (Training)           |

\</div>

---

## 🏗️ Model Architecture

BaronGPT follows a decoder-only Transformer architecture with causal self-attention and autoregressive next-token prediction.

```mermaid
flowchart TD
    A["📝 Input Text"] --> B["Byte-Level BPE Tokenizer"]
    B --> C["Token IDs"]
    C --> D["Token + Positional Embeddings"]
    D --> E["Decoder Block 1"]
    E --> F["Decoder Block 2"]
    F --> G["Decoder Block 3"]
    G --> H["Decoder Block 4"]
    H --> I["Final RMSNorm"]
    I --> J["Weight-Tied LM Head"]
    J --> K["Temperature + Top-K Sampling"]
    K --> L["Generated Token"]
    L -. "Autoregressive Loop" .-> C

    style A fill:#1e293b,color:#fff
    style D fill:#1e3a8a,color:#fff
    style E fill:#312e81,color:#fff
    style F fill:#312e81,color:#fff
    style G fill:#312e81,color:#fff
    style H fill:#312e81,color:#fff
    style J fill:#065f46,color:#fff
    style L fill:#065f46,color:#fff
```

### 🔬 Inside Each Transformer Block

Each decoder block consists of:

1. Pre-normalization using RMSNorm.
2. Causal multi-head self-attention.
3. Residual connection.
4. RMSNorm.
5. Feed-forward network with GELU activation.
6. Second residual connection.

\<details>
\<summary>\<b>🔍 Explore Attention Mechanism\</b>\</summary>

**Causal Multi-Head Self-Attention**

The attention mechanism allows each token to use information from previous tokens and itself, while preventing access to future tokens.

- Number of heads: 4
- Dimension per head: 64
- Total embedding dimension: 256
- Causal masking: Upper-triangular mask

Each attention head independently computes contextual relationships before their outputs are concatenated.

\</details>

\<details>
\<summary>\<b>📐 Explore Tensor Dimensions\</b>\</summary>

| Stage             | Tensor Shape    |
| ----------------- | --------------- |
| Input IDs         | `[B, T]`        |
| Embeddings        | `[B, T, 256]`   |
| Attention Q/K/V   | `[B, 4, T, 64]` |
| Attention Output  | `[B, T, 256]`   |
| FFN Expansion     | `[B, T, 1024]`  |
| FFN Projection    | `[B, T, 256]`   |
| Vocabulary Logits | `[B, T, 16000]` |

`B` = Batch Size, `T` = Sequence Length.

\</details>

---

## 🧩 Custom Tokenizer

BaronGPT uses a custom **Byte-Level Byte Pair Encoding (BPE)** tokenizer trained using Hugging Face Tokenizers.

| Feature        | Implementation          |
| -------------- | ----------------------- |
| Tokenization   | Byte-Level BPE          |
| Vocabulary     | 16,000                  |
| Special Tokens | PAD, UNK, BOS, EOS      |
| Chat Tokens    | System, User, Assistant |

The tokenizer converts input text into token IDs that the Transformer can process.

---

## 🔥 Training Pipeline

The model is trained using next-token prediction with cross-entropy loss.

\<div align="center">

### Verified Training Progress

\<img src="[https://geps.dev/progress/60?dangerColor=ef4444&warningColor=f59e0b&successColor=10b981](https://geps.dev/progress/60?dangerColor=ef4444\&warningColor=f59e0b\&successColor=10b981)" width="80%" alt="60% training progress"/>

### 9,000 / 15,000 Steps

**60% of configured training target**

\</div>

| Training Configuration | Value                 |
| ---------------------- | --------------------- |
| Dataset                | TinyStories           |
| Objective              | Next-Token Prediction |
| Loss                   | Cross-Entropy         |
| Optimizer              | AdamW                 |
| Learning Rate          | 3e-4                  |
| Batch Size             | 8                     |
| Sequence Length        | 256                   |
| Weight Decay           | 0.01                  |
| Gradient Clipping      | 1.0                   |
| Hardware               | CPU                   |

\<details>
\<summary>\<b>💾 Checkpoint Recovery\</b>\</summary>

The checkpoint system saves:

- Model weights.
- Optimizer state.
- Training step.

This allows training to resume from a saved checkpoint instead of restarting the entire training process.

\</details>

> **Training transparency:** The verified checkpoint is at 9,000 steps. The full 15,000-step target, final validation loss, perplexity and quantitative benchmarks have not yet been established.

---

## ⚙️ Technology Stack

\<div align="center">

| Category        | Technologies            |
| --------------- | ----------------------- |
| Programming     | Python                  |
| Deep Learning   | PyTorch                 |
| Tokenization    | Hugging Face Tokenizers |
| Dataset         | Hugging Face Datasets   |
| Interface       | Gradio                  |
| Deployment      | Hugging Face Spaces     |
| Version Control | Git & GitHub            |

\</div>

---

## 📁 Project Structure

```text
BaronGPT/
│
├── gpt_cpu.py             # Transformer architecture
├── dataset.py             # Dataset preparation
├── dataloader_cpu.py      # Batching and data loading
├── train_tokenizer.py    # Custom BPE tokenizer
├── train.py               # Model training
├── checkpoint.py          # Save and resume training
├── generate.py             # Autoregressive generation
├── chat.py                 # Conversational interface
├── clean_chat.py           # Chat formatting helper
├── make_chat_only.py       # Chat-only conversion
│
├── tokenizer.json          # Trained tokenizer
├── requirements.txt        # Dependencies
├── README.md               # Documentation
└── .gitignore              # Excluded files
```

Large datasets and model checkpoints are excluded from GitHub to keep the repository lightweight.

---

## 💻 Run BaronGPT Locally

### 1. Clone the repository

```bash
git clone https://github.com/Yogesh-w7/BaronGPT.git

cd BaronGPT
```

### 2. Install dependencies

```bash
pip install torch tokenizers datasets gradio
```

### 3. Prepare the dataset

```bash
python dataset.py
```

### 4. Train the tokenizer

```bash
python train_tokenizer.py
```

### 5. Train BaronGPT

```bash
python train.py
```

### 6. Generate text

```bash
python generate.py
```

### 7. Start the chat interface

```bash
python chat.py
```

**Note:** Local training and inference require the corresponding dataset, tokenizer and checkpoint files. Training can be computationally demanding on CPU.

---

## 🛣️ Development Roadmap

| Feature                        | Status      |
| ------------------------------ | ----------- |
| Decoder-only Transformer       | ✅ Completed |
| Causal Multi-Head Attention    | ✅ Completed |
| RMSNorm and GELU               | ✅ Completed |
| Custom BPE Tokenizer           | ✅ Completed |
| Checkpoint Saving and Recovery | ✅ Completed |
| Autoregressive Generation      | ✅ Completed |
| Hugging Face Deployment        | ✅ Completed |
| Complete 15K Training Run      | 🔄 Planned  |
| Validation Loss and Perplexity | 🔄 Planned  |
| Quantitative Benchmarks        | 🔄 Planned  |
| KV Cache Optimization          | 🔄 Planned  |
| Instruction Fine-Tuning        | 🔄 Planned  |
| Improved Chat Interface        | 🔄 Planned  |

---

## ⚠️ Current Limitations

BaronGPT is an educational language-modeling experiment, not a production-ready general-purpose assistant.

- Compact model capacity (7.31M parameters).
- Limited context window of 256 tokens.
- Grammar and coherence inconsistencies.
- Occasional repetitive text generation.
- Conversational instruction-following needs further fine-tuning.
- Full training and evaluation are still in progress.

## 🎓 What I Learned

Building BaronGPT provided hands-on experience with:

- GPT-style Transformer architecture and decoder blocks.
- Causal attention and next-token prediction.
- Custom Byte-Level BPE tokenization.
- PyTorch model development.
- Training loops, optimization and checkpoint recovery.
- Autoregressive decoding and sampling strategies.
- Deployment of machine learning applications using Gradio and Hugging Face Spaces.

---

## 👨‍💻 About the Developer

\<div align="center">

### Yogesh Waghmare

**Computer Science Engineering Graduate | AI/ML Developer**

Interested in Deep Learning, Transformer Architectures and Generative AI.

\<a href="[https://github.com/Yogesh-w7](https://github.com/Yogesh-w7)"> \<img src="[https://img.shields.io/badge/GitHub-Yogesh--w7-181717?style=for-the-badge&logo=github](https://img.shields.io/badge/GitHub-Yogesh--w7-181717?style=for-the-badge\&logo=github)"/> \</a>

\<a href="[https://huggingface.co/spaces/wyogesh009/barongpt-demo](https://huggingface.co/spaces/wyogesh009/barongpt-demo)"> \<img src="[https://img.shields.io/badge/Hugging%20Face-BaronGPT-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black](https://img.shields.io/badge/Hugging%20Face-BaronGPT-FFD21E?style=for-the-badge\&logo=huggingface\&logoColor=black)"/> \</a>

\<a href="[https://github.com/Yogesh-w7/BaronGPT](https://github.com/Yogesh-w7/BaronGPT)"> \<img src="[https://img.shields.io/badge/Project-BaronGPT-6366F1?style=for-the-badge&logo=github](https://img.shields.io/badge/Project-BaronGPT-6366F1?style=for-the-badge\&logo=github)"/> \</a>

\</div>

---

\<div align="center">

### ⭐ Explore. Experiment. Build from Scratch.

**BaronGPT — Understanding the foundations of GPT, one token at a time.**

\<a href="#-barongpt--custom-gpt-style-language-model">⬆ Back to Top\</a>

\<img src="[https://capsule-render.vercel.app/api?type=waving&color=0:0B1120,50:312E81,100:6366F1&height=120&section=footer](https://capsule-render.vercel.app/api?type=waving\&color=0:0B1120,50:312E81,100:6366F1\&height=120\&section=footer)" width="100%"/>

\</div>
