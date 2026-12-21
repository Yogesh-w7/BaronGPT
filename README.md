<div align="center">

# 🧠 BaronGPT

### Custom GPT-Style Decoder-Only Transformer Built from Scratch in PyTorch

*From Byte-Level BPE tokenization and next-token training to checkpoint recovery, autoregressive generation, and live Gradio deployment.*

<p>
  <a href="https://huggingface.co/spaces/wyogesh009/barongpt-demo">
    <img src="https://img.shields.io/badge/🤗_Try_Live_Demo-Hugging_Face-FACC15?style=for-the-badge" alt="Try BaronGPT Live Demo"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT">
    <img src="https://img.shields.io/badge/GitHub-Source_Code-181717?style=for-the-badge&logo=github" alt="GitHub Source Code"/>
  </a>
  <a href="#-installation--usage">
    <img src="https://img.shields.io/badge/Quick_Start-Setup_Guide-2563EB?style=for-the-badge&logo=python&logoColor=white" alt="Quick Start"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT/issues">
    <img src="https://img.shields.io/badge/Feedback-Report_Issue-16A34A?style=for-the-badge&logo=github" alt="Report Issue"/>
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Parameters-7.31M-6366F1?style=flat-square" alt="Parameters 7.31M"/>
  <img src="https://img.shields.io/badge/Vocabulary-16%2C000-0EA5E9?style=flat-square" alt="Vocabulary 16,000"/>
  <img src="https://img.shields.io/badge/Context-256_Tokens-14B8A6?style=flat-square" alt="Context 256 Tokens"/>
  <img src="https://img.shields.io/badge/Checkpoint-9K_%2F_15K_Steps-F59E0B?style=flat-square" alt="Checkpoint 9K / 15K Steps"/>
  <img src="https://img.shields.io/badge/Hardware-CPU_Trained-64748B?style=flat-square" alt="CPU Trained"/>
  <img src="https://img.shields.io/badge/UI-Gradio-FF7C00?style=flat-square" alt="Gradio"/>
</p>

<p>
  <a href="#-live-demo"><strong>Live Demo</strong></a> ·
  <a href="#-key-highlights"><strong>Highlights</strong></a> ·
  <a href="#-model-architecture"><strong>Architecture</strong></a> ·
  <a href="#-training-configuration"><strong>Training</strong></a> ·
  <a href="#-installation--usage"><strong>Quick Start</strong></a> ·
  <a href="#-roadmap--limitations"><strong>Roadmap</strong></a> ·
  <a href="#-author"><strong>Author</strong></a>
</p>

</div>

---

## 📖 Overview

**BaronGPT** is a lightweight, decoder-only Transformer language model built from scratch using **PyTorch**. It implements the foundational building blocks behind modern GPT-style models—including **causal multi-head self-attention**, **learned positional embeddings**, **RMSNorm**, **GELU activation**, **residual connections**, and **tied input-output embeddings**.

The repository covers the full end-to-end LLM workflow: tokenizer training, dataset preparation, next-token prediction training, checkpoint recovery, autoregressive text generation, and conversational experimentation.

| Metric | Value | Status |
| :--- | :--- | :--- |
| **Total Parameters** | `7,309,568` (7.31M) | Verified |
| **Vocabulary Size** | `16,000` (Byte-Level BPE) | Implemented |
| **Transformer Blocks** | `4` layers · `4` heads · `256` dim | Implemented |
| **Training Progress** | `9,000 / 15,000` steps | In progress |
| **Hardware Support** | CPU-compatible pipeline | Implemented |
| **Interactive Demo** | Hugging Face Spaces + Gradio | Live |

---

## 🚀 Live Demo

<div align="center">

Try autoregressive text generation directly in your browser with no local setup required.

[[https://img.shields.io/badge/Launch_Interactive_Demo-barongpt--demo-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000]](https://huggingface.co/spaces/wyogesh009/barongpt-demo)

</div>

### ✨ Sample Generation Results

<details open>
<summary><strong>📖 Example 1 – Story Generation</strong> <em>(click to toggle)</em></summary>

<br/>

**Prompt**
```text
Once upon a time...
```

**Generated Output**
```text
Once upon a time... Once upon a time there was a little girl named Lily.
She had a toy box that she did not like to draw and find things outside.
One day, she decided to draw about her toy box. She drew a big rainbow
in her room and decided to draw it all over it. But her mom was still
and told her that it was not a toy. Lily tried and tried to fold it.
```

</details>

<details>
<summary><strong>🌳 Example 2 – Text Continuation</strong> <em>(click to toggle)</em></summary>

<br/>

**Prompt**
```text
The is small tree in forest
```

**Generated Output**
```text
The is small tree in forest One day, a little boy was walking by.
He saw the big red apple on the ground. The little boy had scared,
so he decided to ask the rabbit for help to help.
```

</details>

> **Note:** These are unedited outputs from the model's text-generation interface demonstrating basic autoregressive continuation. Grammar, coherence, and repetition can be inconsistent due to the model's compact size (7.31M parameters) and current training step count.

---

## ⭐ Key Highlights

| Feature | Description |
| :--- | :--- |
| 🏗️ **Custom Architecture** | Decoder-only Transformer built from scratch in PyTorch |
| 🎯 **Causal Self-Attention** | Multi-head masked self-attention written from first principles |
| 🔤 **Byte-Level BPE Tokenizer** | Custom tokenizer with a `16,000`-token vocabulary & chat special tokens |
| ⚡ **Modern Norm & FFN** | Pre-norm `RMSNorm`, residual connections, and `GELU` feed-forward layers |
| 🪢 **Weight Tying** | Tied input and output embeddings to cut redundant parameters |
| 💾 **Checkpoint Recovery** | Saves model weights, optimizer state, and progress for safe resumption |
| 🎲 **Controlled Sampling** | Autoregressive generation with **Temperature** and **Top-K** sampling |
| 💬 **Dual Interfaces** | Separate scripts for text generation and multi-turn chat experimentation |
| 🌐 **Web Deployment** | Hosted interactive demo on Hugging Face Spaces using Gradio |

---

## 🏛️ Model Architecture

```mermaid
flowchart TD
    A["Input Text"] --> B["Byte-Level BPE Tokenizer"]
    B --> C["Token IDs"]
    C --> D["Token Embeddings"]
    D --> E["Learned Positional Embeddings"]
    E --> F["Transformer Block 1"]
    F --> G["Transformer Block 2"]
    G --> H["Transformer Block 3"]
    H --> I["Transformer Block 4"]
    I --> J["Final RMSNorm"]
    J --> K["Language Modeling Head (Tied)"]
    K --> L["Next-Token Logits"]
    L --> M["Temperature + Top-K Sampling"]
    M --> N["Generated Text"]
```

<details>
<summary><strong>📐 Full Hyperparameter & Layer Specifications</strong> <em>(click to expand)</em></summary>

<br/>

| Parameter | Configuration |
| :--- | :--- |
| **Model Type** | Decoder-only Transformer |
| **Total Parameters** | `7,309,568` (7.31M) |
| **Transformer Blocks** | `4` |
| **Attention Heads** | `4` |
| **Embedding Dimension** | `256` |
| **Head Dimension** | `64` |
| **Feed-Forward Dimension** | `1,024` |
| **Vocabulary Size** | `16,000` |
| **Maximum Context Length** | `256` tokens |
| **Normalization** | RMSNorm |
| **Activation Function** | GELU |
| **Attention** | Causal Multi-Head Self-Attention |
| **Embeddings** | Learned Token + Positional Embeddings |
| **Weight Tying** | Enabled |
| **Dropout** | `0.1` (during training) |

#### Inside Each Transformer Block
1. `RMSNorm`
2. Multi-Head Causal Self-Attention *(masks future tokens during next-token prediction)*
3. Residual Connection
4. `RMSNorm`
5. `GELU`-based Feed-Forward Network (`256 → 1,024 → 256`)
6. Residual Connection

</details>

---

## 🛠️ Technology Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Hugging_Face_Tokenizers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HF Tokenizers"/>
  <img src="https://img.shields.io/badge/Hugging_Face_Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HF Datasets"/>
  <img src="https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio"/>
  <img src="https://img.shields.io/badge/HF_Spaces-1F2937?style=for-the-badge&logo=huggingface&logoColor=FFD21E" alt="HF Spaces"/>
</p>

| Category | Technology |
| :--- | :--- |
| **Programming Language** | Python |
| **Deep Learning Framework** | PyTorch |
| **Tokenization** | Hugging Face Tokenizers |
| **Dataset Preparation** | Hugging Face Datasets |
| **Model Architecture** | Custom Decoder-Only Transformer |
| **Optimization** | AdamW |
| **Interface** | Gradio |
| **Demo Hosting** | Hugging Face Spaces |
| **Training Hardware** | CPU |

---

## ⚙️ Training Configuration

| Hyperparameter | Value |
| :--- | :--- |
| **Optimizer** | AdamW |
| **Learning Rate** | `0.0003` |
| **Batch Size** | `8` |
| **Sequence Length** | `256` |
| **Weight Decay** | `0.01` |
| **Gradient Clipping** | `1.0` |
| **Training Objective** | Next-Token Prediction (Cross-Entropy Loss) |
| **Dataset Script** | TinyStories preparation pipeline |
| **Verified Checkpoint** | `9,000` steps |
| **Configured Target** | `15,000` steps |

**Progress Indicator:** `████████████░░░░░░░░` **60% (`9,000 / 15,000` steps verified)**

> **Evaluation Transparency:** The verified checkpoint is at **9,000 steps**; completion of the full **15,000-step** target has not yet been established. Final validation loss, perplexity, and quantitative benchmarks have not yet been recorded.

---

## 🧩 Core Components

<details>
<summary><strong>1️⃣ Custom GPT Architecture</strong></summary>

- Token embeddings & learned positional embeddings
- Multi-head causal self-attention
- Feed-forward neural networks (`GELU`)
- `RMSNorm` & residual connections
- Language modeling output head with tied input/output embeddings

</details>

<details>
<summary><strong>2️⃣ Custom Byte-Level BPE Tokenizer</strong></summary>

Trained with Hugging Face Tokenizers at a `16,000`-token vocabulary.

**Special tokens:**
`[PAD]` · `[UNK]` · `[BOS]` · `[EOS]` · `<|system|>` · `<|user|>` · `<|assistant|>`

</details>

<details>
<summary><strong>3️⃣ Training & Checkpoint Pipeline</strong></summary>

- Dataset preparation and tokenization
- Sequential next-token training samples
- Cross-entropy language-modeling loss
- AdamW optimization with gradient clipping (`1.0`)
- Periodic checkpoint saving preserving model weights, optimizer state, and progress
- Checkpoint recovery and training resumption

</details>

<details>
<summary><strong>4️⃣ Autoregressive Text Generation</strong></summary>

- One-token-at-a-time next-token prediction
- Temperature-based scaling
- Top-K sampling
- End-of-sequence (`[EOS]`) stopping
- Context-window management (`256` tokens)

</details>

<details>
<summary><strong>5️⃣ Conversational Interface</strong></summary>

A separate interface for experimenting with multi-turn prompts using conversation history. Because the model is primarily trained for next-token prediction, consistent instruction-following requires further instruction fine-tuning.

</details>

---

## 📁 Project Structure

<details>
<summary><strong>🗂️ View Repository Tree</strong> <em>(click to expand)</em></summary>

```text
BaronGPT/
│
├── gpt_cpu.py            # Custom decoder-only Transformer (CPU)
├── dataset.py            # TinyStories dataset preparation
├── dataloader_cpu.py     # CPU-friendly batch data loader
├── train_tokenizer.py    # Byte-Level BPE tokenizer training (16K vocab)
├── train.py              # Main training loop (AdamW + next-token loss)
├── checkpoint.py         # Checkpoint saving, loading & recovery
├── generate.py           # Autoregressive text generation (Temp + Top-K)
├── chat.py               # Conversational multi-turn interface
├── clean_chat.py         # Chat utility / output cleanup
├── make_chat_only.py     # Chat-only conversion script
│
├── tokenizer.json        # Trained tokenizer configuration
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
└── .gitignore            # Excludes large datasets & checkpoints
```

> Large datasets and trained model checkpoints are excluded via `.gitignore` to keep the repository lightweight.

</details>

---

## ⚡ Installation & Usage

### 1. Clone & Install

```bash
git clone [https://github.com/Yogesh-w7/BaronGPT.git](https://github.com/Yogesh-w7/BaronGPT.git)
cd BaronGPT
pip install torch tokenizers datasets gradio
```

### 2. Run the Pipeline

| Step | Action | Command |
| :---: | :--- | :--- |
| **1** | Prepare the dataset | `python dataset.py` |
| **2** | Train the tokenizer | `python train_tokenizer.py` |
| **3** | Train the model | `python train.py` |
| **4** | Generate text | `python generate.py` |
| **5** | Start chat interface | `python chat.py` |

> **Note:** Training and inference require the corresponding local dataset, tokenizer, and model checkpoint files along with sufficient compute resources.

---

## 🗺️ Roadmap & Limitations

### Current Limitations
- Compact model capacity (`7.31M` parameters) and `256`-token context window.
- Grammar errors, repetition, and inconsistent responses can occur.
- Conversational instruction-following is not yet fully developed.
- Validation loss and perplexity evaluation are pending.
- Built as an educational experiment, not a production general-purpose assistant.

### Implementation Checklist & Future Work

- [x] Custom decoder-only Transformer architecture in PyTorch
- [x] Multi-head causal self-attention, RMSNorm, GELU & weight tying
- [x] Byte-Level BPE tokenizer (`16,000` vocab)
- [x] Checkpoint saving, loading & training resumption
- [x] Autoregressive generation (Temperature & Top-K)
- [x] Live Gradio demo on Hugging Face Spaces
- [ ] Complete the planned `15,000` training steps
- [ ] Add validation loss & perplexity evaluation
- [ ] Add quantitative generation-quality benchmarks
- [ ] Implement KV caching for faster CPU inference
- [ ] Experiment with learning-rate scheduling & sampling strategies
- [ ] Fine-tune on conversational & instruction-following datasets
- [ ] Upgrade the interactive chat interface

---

## 🎓 Learning Outcomes

- Deep understanding of GPT-style Transformer internals.
- Implementing causal multi-head self-attention from scratch in PyTorch.
- Training and integrating a custom Byte-Level BPE tokenizer.
- Designing next-token prediction data pipelines and checkpoint recovery workflows.
- Building autoregressive text-generation pipelines with sampling controls.
- Deploying interactive ML apps using **Gradio** and **Hugging Face Spaces**.

---

## 👨‍💻 Author

<div align="center">

### **Yogesh Waghmare**
*Computer Science Engineering Graduate*

<p>
  <a href="https://github.com/Yogesh-w7">
    <img src="https://img.shields.io/badge/GitHub-Yogesh--w7-181717?style=for-the-badge&logo=github" alt="GitHub"/>
  </a>
  <a href="https://huggingface.co/spaces/wyogesh009/barongpt-demo">
    <img src="https://img.shields.io/badge/Hugging_Face-barongpt--demo-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Demo"/>
  </a>
  <a href="https://github.com/Yogesh-w7/BaronGPT">
    <img src="https://img.shields.io/badge/Repository-BaronGPT-2563EB?style=for-the-badge&logo=git&logoColor=white" alt="Repository"/>
  </a>
</p>

<br/>

*BaronGPT is an independent educational and experimental project developed to understand and implement the foundations of GPT-style language models from scratch using PyTorch.*

<a href="#-barongpt">⬆️ Back to top</a>

</div>
