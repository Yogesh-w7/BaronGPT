<div align="center">

# BaronGPT

**Custom GPT-style Decoder-Only Transformer built from scratch in PyTorch**

From Byte-Level BPE tokenization and next-token training to checkpoint recovery, autoregressive generation, and live Gradio deployment.

<br/>

[![Live Demo](https://img.shields.io/badge/🤗_Live_Demo-Hugging_Face-FACC15?style=for-the-badge)](https://huggingface.co/spaces/wyogesh009/barongpt-demo)
[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?style=for-the-badge&logo=github)](https://github.com/Yogesh-w7/BaronGPT)
[![Issues](https://img.shields.io/badge/Feedback-Issues-16A34A?style=for-the-badge&logo=github)](https://github.com/Yogesh-w7/BaronGPT/issues)

<br/>

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Parameters](https://img.shields.io/badge/Parameters-7.31M-6366F1?style=flat-square)
![Vocabulary](https://img.shields.io/badge/Vocabulary-16%2C000-0EA5E9?style=flat-square)
![Context](https://img.shields.io/badge/Context-256_Tokens-14B8A6?style=flat-square)
![Checkpoint](https://img.shields.io/badge/Checkpoint-9K_/_15K-F59E0B?style=flat-square)
![Hardware](https://img.shields.io/badge/Hardware-CPU-64748B?style=flat-square)
![UI](https://img.shields.io/badge/UI-Gradio-FF7C00?style=flat-square)

</div>

---

## Overview

BaronGPT is a lightweight decoder-only Transformer language model implemented entirely from scratch in PyTorch. It includes the core components of modern GPT-style architectures: causal multi-head self-attention, learned positional embeddings, RMSNorm, GELU activations, residual connections, and tied input-output embeddings.

The repository covers the full pipeline: tokenizer training, dataset preparation, next-token prediction training, checkpoint recovery, autoregressive generation, and a live Gradio demo.

| Metric                  | Value                          | Status      |
|-------------------------|--------------------------------|-------------|
| Total Parameters        | 7,309,568 (7.31M)              | Verified    |
| Vocabulary Size         | 16,000 (Byte-Level BPE)        | Implemented |
| Transformer Blocks      | 4 layers · 4 heads · 256 dim   | Implemented |
| Training Progress       | 9,000 / 15,000 steps           | In progress |
| Hardware                | CPU-compatible                 | Implemented |
| Interactive Demo        | Hugging Face Spaces + Gradio   | Live        |

---

## Live Demo

Try autoregressive text generation directly in the browser:

**[Launch Interactive Demo →](https://huggingface.co/spaces/wyogesh009/barongpt-demo)**

### Sample Outputs

<details>
<summary><strong>Story Generation</strong></summary>

**Prompt**
```text
Once upon a time...
