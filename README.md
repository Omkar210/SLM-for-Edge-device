# 🧠 Small Language Model (SLM) for Joint Intent Classification & Slot Filling
> **Team Hexagon — Offline Voice & Text Assistant Brain**  
> *A high-performance, lightweight, fully on-device joint Natural Language Understanding (NLU) engine built with PyTorch, Bidirectional GRU, and Conditional Random Fields (CRF).*

---

## 📸 Interactive Demo Preview

![Team Hexagon SLM Interactive Demo](TeamHexagon_SLM/demo/demo_image.png)

*Figure 1: Interactive CLI Assistant running sub-millisecond on-device intent classification and slot entity parsing.*

---

## 📋 Project Summary

In edge-computing and voice assistant systems, low latency, 100% privacy, and deterministic structured outputs are crucial. Traditional cloud-hosted Large Language Models (LLMs) suffer from heavy memory requirements (multiple GBs of RAM), network latency, API costs, and potential hallucinations.

This project implements a lightweight **Small Language Model (SLM)** engineered for joint **Intent Classification + Slot Filling**. It parses natural language user commands into structured, schema-compliant JSON objects with **sub-millisecond latency** without requiring internet connectivity or cloud APIs.

### 🌟 Key Performance Indicators
- ⚡ **Ultra-Fast Inference**: **0.91 ms** average latency per utterance on a single CPU core.
- 🚀 **High Throughput**: Serves **> 1,090 queries per second** locally.
- 📦 **Compact Footprint**: Model binary is only **7.10 MB** (`model.pt`), with a **358 KB** vocabulary map (`vocab.json`).
- 🎯 **High Accuracy Metrics**:
  - **Intent Classification Accuracy**: **98.34%**
  - **Slot Filling Span Micro F1-Score**: **93.23%**
  - **Token-Level BIO Tag Accuracy**: **96.22%**
  - **Joint Frame Exact Match Accuracy**: **83.57%**
- 🔒 **100% On-Device & Private**: Zero external network dependencies or API calls.
- 🛡️ **Guaranteed Output Schema**: Post-processing guarantees valid, schema-aligned JSON objects for application backends.

---

## 🏗️ System Architecture

The model uses a **Joint Dual-Head Encoder Architecture**: a shared 2-layer Bidirectional GRU (BiGRU) contextualizes input token embeddings, feeding simultaneously into a sentence-level Intent Classifier Head and a token-level Slot Tagging CRF Head.

```
                      Raw User Utterance (String)
                                  │
                                  ▼
                    ┌──────────────────────────┐
                    │  Preprocessing & Regex   │  Lowercase, tokenize, strip quotes,
                    │       Tokenizer          │  pad/truncate to max_len=32
                    └──────────────────────────┘
                                  │
                                  ▼
                    ┌──────────────────────────┐
                    │     Embedding Layer      │  Token IDs → 128-dim vectors
                    └──────────────────────────┘
                                  │
                                  ▼
                    ┌──────────────────────────┐  2-Layer Bidirectional GRU
                    │      BiGRU Encoder       │  (128 hidden dim per direction,
                    │                          │   256-dim output, Dropout=0.5)
                    └──────────────────────────┘
                                  │
                  ┌───────────────┴───────────────┐
                  ▼                               ▼
    ┌──────────────────────────┐    ┌──────────────────────────┐
    │   Intent Branch Head     │    │    Slot Branch Head      │
    │    (Sentence-Level)      │    │      (Token-Level)       │
    └──────────────────────────┘    └──────────────────────────┘
                  │                               │
                  ▼                               ▼
    ┌──────────────────────────┐    ┌──────────────────────────┐
    │  FC → Softmax Classifier │    │  FC → Linear Projection  │
    │    (7 Intent Classes)    │    │    (72 BIO Tag Logits)   │
    └──────────────────────────┘    └──────────────────────────┘
                  │                               │
                  │                               ▼
                  │                 ┌──────────────────────────┐
                  │                 │        CRF Layer         │
                  │                 │  Global Path Decoding    │
                  │                 └──────────────────────────┘
                  │                               │
                  ▼                               ▼
            Predicted Intent              Predicted BIO Slot Tags
                  │                               │
                  └───────────────┬───────────────┘
                                  ▼
                    ┌──────────────────────────┐
                    │  Intent-Aware JSON Engine│  Remap slots, extract entities,
                    │    (Post-Processing)     │  merge spans & enforce schema
                    └──────────────────────────┘
                                  │
                                  ▼
                   {"intent": "...", "slots": {...}}
```

### Joint Multi-Task Loss Formulation

$$\mathcal{L}_{\text{joint}} = \mathcal{L}_{\text{intent\_ce}} + \lambda \times \mathcal{L}_{\text{slot\_nll}}$$

Where:
- $\mathcal{L}_{\text{intent\_ce}}$ is the Cross-Entropy loss for intent classification.
- $\mathcal{L}_{\text{slot\_nll}}$ is the Negative Log-Likelihood of the target BIO sequence under the linear-chain CRF model.
- $\lambda = 1.0$ balances both task losses during backpropagation.

---

## 📂 Supported Intents & Slot Schema

| Intent Class | Core Extracted Entities / Slots | Example User Query |
|---|---|---|
| `PlayMusic` | `artist`, `music_item`, `playlist`, `service`, `genre`, `year` | *"play a song by adele"* |
| `AddToPlaylist` | `playlist`, `music_item`, `artist`, `entity_name` | *"put this track onto my workout playlist"* |
| `GetWeather` | `city`, `state`, `country`, `timeRange`, `condition_description` | *"what's the weather in mumbai this weekend"* |
| `BookRestaurant` | `restaurant_type`, `party_size_number`, `city`, `timeRange`, `cuisine` | *"book a table for four at an italian place tomorrow at 8 pm"* |
| `RateBook` | `object_name`, `object_type`, `rating_value`, `rating_unit` | *"give the novel Dune a rating of four stars"* |
| `SearchCreativeWork` | `object_name`, `object_type` | *"find the documentary Cosmos"* |
| `SearchScreeningEvent`| `movie_name`, `timeRange`, `spatial_relation`, `location_name` | *"are there any shows of Oppenheimer near me tonight"* |

---

## 📊 Benchmark Metrics Summary

Performance evaluated on the SNIPS held-out test dataset (**1,449 unseen test samples**):

### 1. Intent Classification Accuracy
- **Overall Accuracy**: **98.34%**
- **Macro F1-Score**: **98.34%**

| Intent | Precision | Recall | F1-Score |
|---|---|---|---|
| `RateBook` | 100.00% | 100.00% | **100.00%** |
| `BookRestaurant` | 99.05% | 100.00% | **99.52%** |
| `GetWeather` | 100.00% | 98.57% | **99.28%** |
| `AddToPlaylist` | 99.51% | 99.02% | **99.26%** |
| `PlayMusic` | 96.30% | 99.05% | **97.65%** |
| `SearchScreeningEvent` | 98.51% | 96.12% | **97.30%** |
| `SearchCreativeWork` | 95.17% | 95.63% | **95.40%** |

### 2. Slot Filling & Joint Sentence Accuracy
- **Span Micro F1-Score (`seqeval`)**: **93.23%**
- **Token BIO Accuracy**: **96.22%**
- **Joint Frame Exact Sentence Match**: **83.57%** *(Both intent and all BIO slots exactly correct)*

### 3. CPU Latency & Benchmarks
- **Mean Inference Time**: **0.91 ms**
- **Median (p50) Latency**: **0.85 ms**
- **95th Percentile (p95)**: **1.31 ms**
- **Throughput**: **> 1,090 queries/sec**

---

## 🛠️ Repository Directory Structure

```
.
├── TeamHexagon_SLM/              # Core SLM Implementation by Team Hexagon
│   ├── code/                     # Architecture, training, inference & eval code
│   │   ├── model.py              # BiGRU + CRF PyTorch neural network
│   │   ├── infer.py              # Single utterance inference script
│   │   ├── json_formatter.py     # BIO span merging & intent-aware post-processor
│   │   ├── evaluate_all_metrics.py# Comprehensive metrics benchmark suite
│   │   ├── train.py              # Model training script
│   │   ├── export_onnx.py        # ONNX export utility
│   │   └── export_mobile.py      # PyTorch Mobile TorchScript exporter
│   ├── model/                    # Saved weights (model.pt) & vocabulary (vocab.json)
│   ├── demo/                     # Live interactive CLI demo app & demo media
│   │   ├── main.py               # Interactive demo entrypoint
│   │   └── demo_image.png        # Demo UI screenshot
│   └── requirements.txt          # Python dependencies
├── slm-command-understanding/    # SLM Command Understanding module
├── 2016-12-built-in-intents/     # Benchmark dataset 1 (Built-in Intents)
├── 2017-06-custom-intent-engines/ # Benchmark dataset 2 (Custom Intent Engines)
├── 2018-01-Braun-et-al-extension/ # Benchmark dataset 3 (Rasa/Snips extensions)
├── LICENSE                       # License information
└── README.md                     # Main repository documentation
```

---

## 🚀 Quickstart & Setup Guide

### 1. Environment Setup
Install dependencies:
```bash
pip install -r TeamHexagon_SLM/requirements.txt
```

### 2. Launch Interactive CLI Demo
Experience real-time offline NLU intent & slot extraction:
```bash
python TeamHexagon_SLM/demo/main.py
```

### 3. Run Single Query Inference
Run instant prediction on any sentence from the command line:
```bash
python TeamHexagon_SLM/code/infer.py "play a song by adele"
```

**Output:**
```json
{
  "intent": "PlayMusic",
  "slots": {
    "music_item": "song",
    "artist": "adele"
  }
}
```

### 4. Run Benchmark Metric Evaluation
Generate full evaluation report (Accuracy, Slot F1, Joint Exact Match, and Latency):
```bash
python TeamHexagon_SLM/code/evaluate_all_metrics.py
```

---

## 📜 Citation & References

Dataset and benchmarks based on the SNIPS NLU dataset and original evaluation benchmarks:
- **Paper**: [Coucke A. et al., *"Snips Voice Platform: an embedded Spoken Language Understanding system for private-by-design voice interfaces."* 2018](https://arxiv.org/abs/1805.10190) (ICML 2018 PiMLAI).

