# BaronGPT – Custom GPT-Style Language Model Built from Scratch

BaronGPT is a lightweight, decoder-only Transformer language model developed from scratch using **PyTorch**. It implements the fundamental architecture behind GPT-style language models, including causal multi-head self-attention, learned positional embeddings, RMSNorm, GELU activation, residual connections, and tied input-output embeddings.

The project covers the core language-model development workflow, from tokenizer training and dataset preparation to model training, checkpoint management, autoregressive text generation, and conversational experimentation.

\<p align="center">   \<a href="[https://huggingface.co/spaces/wyogesh009/barongpt-demo](https://huggingface.co/spaces/wyogesh009/barongpt-demo)">     \<img src="[https://img.shields.io/badge/🤗%20Try%20Live%20Demo-Hugging%20Face-yellow?style=for-the-badge](https://img.shields.io/badge/🤗%20Try%20Live%20Demo-Hugging%20Face-yellow?style=for-the-badge)" alt="Try BaronGPT Live Demo"/>   \</a>   \<a href="[https://github.com/Yogesh-w7/BaronGPT](https://github.com/Yogesh-w7/BaronGPT)">     \<img src="[https://img.shields.io/badge/GitHub-Source%20Code-black?style=for-the-badge&logo=github](https://img.shields.io/badge/GitHub-Source%20Code-black?style=for-the-badge\&logo=github)" alt="GitHub Source Code"/>   \</a> \</p>

## Live Demo

**Try BaronGPT:** [https://huggingface.co/spaces/wyogesh009/barongpt-demo](https://huggingface.co/spaces/wyogesh009/barongpt-demo)

The model is available through an interactive Hugging Face Space, allowing visitors to experiment with text generation directly in their browser.

### Sample Generation Results

The following are actual examples from the model's text-generation interface.

**Example 1 – Story Generation**

Prompt:

```text
Once upon a time...
```

Generated output:

```text
Once upon a time... Once upon a time there was a little girl named Lily.
She had a toy box that she did not like to draw and find things outside.
One day, she decided to draw about her toy box. She drew a big rainbow
in her room and decided to draw it all over it. But her mom was still
and told her that it was not a toy. Lily tried and tried to fold it.
```

**Example 2 – Text Continuation**

Prompt:

```text
The is small tree in forest
```

Generated output:

```text
The is small tree in forest One day, a little boy was walking by.
He saw the big red apple on the ground. The little boy had scared,
so he decided to ask the rabbit for help to help.
```

*These examples demonstrate basic autoregressive text continuation. Grammar, coherence, and repetition can be inconsistent because of the model's relatively small size and training.*

## Key Highlights

- Built a custom decoder-only Transformer architecture using PyTorch.
- Implemented multi-head causal self-attention from scratch.
- Developed a Byte-Level BPE tokenizer with a 16,000-token vocabulary.
- Implemented RMSNorm, residual connections, and GELU-based feed-forward networks.
- Used tied input and output embeddings to reduce redundant parameters.
- Trained the model using next-token prediction.
- Implemented checkpoint saving, loading, and training resumption.
- Developed autoregressive text generation with temperature and Top-K sampling.
- Created separate text-generation and conversational interfaces.
- Hosted an interactive text-generation demo using Hugging Face Spaces and Gradio.

## Model Architecture

| Parameter              | Configuration                         |
| ---------------------- | ------------------------------------- |
| Model Type             | Decoder-only Transformer              |
| Total Parameters       | 7,309,568 (7.31M)                     |
| Transformer Blocks     | 4                                     |
| Attention Heads        | 4                                     |
| Embedding Dimension    | 256                                   |
| Head Dimension         | 64                                    |
| Feed-Forward Dimension | 1,024                                 |
| Vocabulary Size        | 16,000                                |
| Maximum Context Length | 256 tokens                            |
| Normalization          | RMSNorm                               |
| Activation Function    | GELU                                  |
| Attention              | Causal Multi-Head Self-Attention      |
| Embeddings             | Learned Token + Positional Embeddings |
| Weight Tying           | Enabled                               |
| Dropout                | 0.1 during training                   |

### Architecture Overview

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
    J --> K["Language Modeling Head"]
    K --> L["Next-Token Logits"]
    L --> M["Temperature + Top-K Sampling"]
    M --> N["Generated Text"]
```

### Transformer Block

Each Transformer block consists of:

1. RMSNorm
2. Multi-head causal self-attention
3. Residual connection
4. RMSNorm
5. GELU-based feed-forward network
6. Residual connection

The causal attention mask ensures that each token can attend only to previous tokens and itself during next-token prediction.

## Technology Stack

| Category                | Technology              |
| ----------------------- | ----------------------- |
| Programming Language    | Python                  |
| Deep Learning Framework | PyTorch                 |
| Tokenization            | Hugging Face Tokenizers |
| Dataset Preparation     | Hugging Face Datasets   |
| Model Architecture      | Custom Transformer      |
| Optimization            | AdamW                   |
| Interface               | Gradio                  |
| Model Demo Hosting      | Hugging Face Spaces     |
| Training Hardware       | CPU                     |

## Training Configuration

| Hyperparameter             | Value                 |
| -------------------------- | --------------------- |
| Optimizer                  | AdamW                 |
| Learning Rate              | 0.0003                |
| Batch Size                 | 8                     |
| Sequence Length            | 256                   |
| Weight Decay               | 0.01                  |
| Gradient Clipping          | 1.0                   |
| Configured Training Target | 15,000 steps          |
| Verified Checkpoint        | 9,000 steps           |
| Training Objective         | Next-Token Prediction |

The training pipeline uses a text corpus prepared through the TinyStories dataset script.

Training checkpoints preserve model weights, optimizer state, and training progress, allowing training to resume from a saved checkpoint.

**Training status:** The verified checkpoint is at 9,000 steps. The configured target is 15,000 steps; completion of the full target has not been established.

## Core Components

### 1. Custom GPT Architecture

The model implements the core components of a GPT-style decoder-only Transformer:

- Token embeddings
- Positional embeddings
- Multi-head causal self-attention
- Feed-forward neural networks
- RMSNorm
- Residual connections
- Language modeling output head
- Tied input and output embeddings

### 2. Custom Tokenizer

A Byte-Level BPE tokenizer was trained using Hugging Face Tokenizers with a vocabulary size of 16,000 tokens.

Special tokens include:

- `[PAD]`
- `[UNK]`
- `[BOS]`
- `[EOS]`
- `<|system|>`
- `<|user|>`
- `<|assistant|>`

### 3. Training Pipeline

The training pipeline includes:

- Dataset preparation and tokenization
- Sequential next-token training samples
- Cross-entropy language-modeling loss
- AdamW optimization
- Gradient clipping
- Periodic checkpoint saving
- Checkpoint recovery and training resumption

### 4. Autoregressive Text Generation

BaronGPT generates text by predicting one token at a time based on the preceding context.

Generation features include:

- Temperature-based sampling
- Top-K sampling
- End-of-sequence stopping
- Context-window management
- Autoregressive token generation

### 5. Conversational Interface

A separate conversational interface was developed to experiment with multi-turn interactions using conversation history.

The model is primarily trained for next-token prediction. Instruction-following and conversational consistency require further instruction fine-tuning.

## Training Results and Implementation Status

| Metric                     | Result       |
| -------------------------- | ------------ |
| Total Parameters           | 7,309,568    |
| Vocabulary Size            | 16,000       |
| Transformer Blocks         | 4            |
| Training Progress          | 9,000 steps  |
| Configured Training Target | 15,000 steps |
| Checkpoint Saving          | Implemented  |
| Checkpoint Recovery        | Implemented  |
| CPU Compatibility          | Implemented  |
| Text Generation            | Implemented  |
| Conversational Interface   | Implemented  |
| Hugging Face Demo          | Available    |

**Evaluation note:** Final validation loss, perplexity, benchmark scores, and quantitative generation-quality results have not yet been established. No benchmark accuracy or performance claims are made.

## Project Structure

```text
BaronGPT/
│
├── gpt_cpu.py
├── dataset.py
├── dataloader_cpu.py
├── train_tokenizer.py
├── train.py
├── checkpoint.py
├── generate.py
├── chat.py
├── clean_chat.py
├── make_chat_only.py
│
├── tokenizer.json
├── requirements.txt
├── README.md
└── .gitignore
```

Large datasets and trained model checkpoints are excluded from the GitHub repository to keep the source-code repository lightweight.

## Installation and Usage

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

### 5. Train the model

```bash
python train.py
```

### 6. Generate text

```bash
python generate.py
```

### 7. Start the conversational interface

```bash
python chat.py
```

**Note:** Training and inference require the corresponding dataset, tokenizer, and model checkpoint files. The training scripts are provided for experimentation; running them requires the appropriate local files and compute resources.

## Current Limitations

- Relatively small model capacity (7.31M parameters).
- Limited context window of 256 tokens.
- Generation quality is constrained by model size and training.
- Grammatical errors, repetition, and inconsistent responses may occur.
- Conversational instruction-following is not fully developed.
- Validation loss and perplexity evaluation are pending.
- The current model is an educational experiment, not a production-ready general-purpose assistant.

## Future Improvements

- Complete the planned 15,000 training steps.
- Implement validation loss and perplexity evaluation.
- Add quantitative generation evaluation.
- Improve CPU inference efficiency.
- Implement KV caching for faster generation.
- Experiment with learning-rate scheduling.
- Improve text-generation sampling strategies.
- Fine-tune on conversational and instruction-following datasets.
- Improve the interactive chat interface.

## Learning Outcomes

This project provided practical experience in:

- Understanding Transformer architecture.
- Implementing causal self-attention using PyTorch.
- Building a custom Byte-Level BPE tokenizer.
- Preparing datasets for language-model training.
- Implementing next-token prediction.
- Managing model checkpoints and training workflows.
- Developing autoregressive text-generation systems.
- Hosting a machine-learning model through Hugging Face Spaces and Gradio.

## Author

**Yogesh Waghmare**

Computer Science Engineering Graduate

- GitHub: [https://github.com/Yogesh-w7](https://github.com/Yogesh-w7)
- Live Demo: [https://huggingface.co/spaces/wyogesh009/barongpt-demo](https://huggingface.co/spaces/wyogesh009/barongpt-demo)
- Project Repository: [https://github.com/Yogesh-w7/BaronGPT](https://github.com/Yogesh-w7/BaronGPT)

---

*BaronGPT is an independent educational and experimental project developed to understand and implement the foundations of GPT-style language models from scratch using PyTorch.*
