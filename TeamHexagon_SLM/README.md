# 🧠 Team Hexagon � Small Language Model (SLM) for Joint Intent Classification & Slot Filling

> **Offline Voice / Text Assistant Brain**  
> *A high-performance, lightweight, fully on-device joint NLU model powered by PyTorch, Bidirectional GRU, and Conditional Random Fields (CRF).*

---

## 📋 Executive Summary

In voice and text assistant applications, latency, privacy, and output determinism are critical constraints. Traditional generative Large Language Models (LLMs) suffer from high memory footprints (gigabytes of RAM), cloud latency overhead, network dependency, and potential JSON generation hallucinations.

This project implements a **Small Language Model (SLM)** specifically engineered for joint **Intent Classification + Slot Filling**. It converts plain-English spoken or typed user utterances into structured machine-readable JSON objects with **sub-millisecond latency** and **zero cloud dependency**.

### 🌟 Key Highlights & Performance Indicators
- ⚡ **Near-Instant Execution**: **0.91 ms** average inference latency per utterance on a single CPU core.
- 🚀 **High Throughput**: Serves **> 1,090 queries per second** locally.
- 📦 **Ultra-Lightweight Footprint**: Unquantized model checkpoint is only **7.10 MB** (`model.pt`), with a **358 KB** vocabulary map (`vocab.json`).
- 🎯 **High Accuracy**:
  - **Intent Classification Accuracy**: **98.34%**
  - **Slot Filling Span F1-Score (`seqeval`)**: **93.23%**
  - **Token-Level BIO Tag Accuracy**: **96.22%**
  - **Joint Frame Exact Sentence Match**: **83.57%**
- 🔒 **100% Offline & Private**: Runs fully on-device with zero external API calls.
- 🛡️ **Guaranteed Output Determinism**: Always emits valid, schema-aligned JSON conforming to the exact intent ontology.

---

## 🏗️ Model Architecture

The model adopts a **Joint Dual-Head Encoder** architecture: a shared 2-layer Bidirectional GRU (BiGRU) contextualizes the input sequence, feeding into both a sentence-level Intent Softmax Classification Head and a token-level Slot Tagging CRF Head.

```
                      Raw User Utterance (String)
                                  │
                                  ▼
                    ┌──────────────────────────┐
                    │  Preprocessing & Regex   │  lower, tokenize, strip quotes,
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
                  │                 │  CRF Layer (Viterbi)     │
                  │                 │  Global Path Decoding    │
                  │                 └──────────────────────────┘
                  │                               │
                  ▼                               ▼
            Predicted Intent              Predicted BIO Slot Tags
                  │                               │
                  └───────────────┬───────────────┘
                                  ▼
                    ┌──────────────────────────┐
                    │  Intent-Aware JSON Engine│  Remap slots, extract types,
                    │    (Post-Processing)     │  merge spans & filter schema
                    └──────────────────────────┘
                                  │
                                  ▼
                  {"intent": "...", "slots": {...}}
```

### Mathematical Formulation & Loss Function
The model is trained end-to-end using a joint multi-task loss function combining **Cross-Entropy Loss** for intent classification and **Negative Log-Likelihood (NLL)** for slot sequence tagging under the CRF layer:

$$\mathcal{L}_{\text{joint}} = \mathcal{L}_{\text{intent\_ce}} + \lambda \times \mathcal{L}_{\text{slot\_nll}}$$

Where:
- $\mathcal{L}_{\text{intent\_ce}} = -\sum_{c=1}^{C} y_c \log(\hat{y}_c)$
- $\mathcal{L}_{\text{slot\_nll}} = -\log P(\mathbf{y}_{\text{slot}} \mid \mathbf{X})$ via linear-chain CRF partition function computation.
- $\lambda = 1.0$ (joint task balancing hyperparameter).

---

## 📂 Intents & Slot Schema Ontology

The model is trained on the standard **SNIPS NLU Benchmark Dataset** covering 7 intents:

| Intent Class | Core Slots | Example Utterance |
|---|---|---|
| `PlayMusic` | `artist`, `music_item`, `playlist`, `service`, `sort`, `year`, `genre` | *"play a song by adele"* |
| `AddToPlaylist` | `playlist`, `music_item`, `artist`, `entity_name`, `playlist_owner` | *"put this track onto my workout playlist"* |
| `GetWeather` | `city`, `timeRange`, `state`, `country`, `condition_description` | *"what's the weather in mumbai this weekend"* |
| `BookRestaurant` | `restaurant_type`, `party_size_number`, `city`, `timeRange`, `cuisine` | *"book a table for four at an italian place tomorrow at 8 pm"* |
| `RateBook` | `object_name`, `object_type`, `rating_value`, `rating_unit`, `best_rating` | *"give the novel Dune a rating of four out of five stars"* |
| `SearchCreativeWork` | `object_name`, `object_type` | *"find the movie Inception"* |
| `SearchScreeningEvent`| `movie_name`, `timeRange`, `spatial_relation`, `location_name` | *"are there any shows of Oppenheimer near me tonight"* |

---

## 📊 Comprehensive Benchmark Evaluation Results

Evaluated on the held-out test split (**1,449 unseen test examples**):

### 1. Intent Classification Metrics
- **Overall Accuracy**: **98.34%**
- **Macro Precision / Recall / F1**: **98.36% / 98.34% / 98.34%**

| Intent Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `RateBook` | **100.00%** | **100.00%** | **100.00%** | 205 |
| `BookRestaurant` | **99.05%** | **100.00%** | **99.52%** | 208 |
| `GetWeather` | **100.00%** | **98.57%** | **99.28%** | 210 |
| `AddToPlaylist` | **99.51%** | **99.02%** | **99.26%** | 204 |
| `PlayMusic` | **96.30%** | **99.05%** | **97.65%** | 210 |
| `SearchScreeningEvent` | **98.51%** | **96.12%** | **97.30%** | 206 |
| `SearchCreativeWork` | **95.17%** | **95.63%** | **95.40%** | 206 |

### 2. Slot Filling Sequence Labeling Metrics (`seqeval`)
- **Span-Level Precision**: **92.73%**
- **Span-Level Recall**: **93.73%**
- **Span-Level Micro F1-Score**: **93.23%**
- **Token-Level BIO Accuracy**: **96.22%**

### 3. Joint Frame Exact Sentence Match
- **Sentence-Level Exact Match Accuracy**: **83.57%** (1,211 / 1,449 sentences where BOTH intent AND all BIO slot tags are 100% exact matches).

### 4. Operational Latency & Footprint Metrics (Single CPU Core)
- **Model Checkpoint Size**: **7.10 MB** (`model.pt`)
- **Vocab File Size**: **358.19 KB** (`vocab.json`)
- **Mean Inference Latency**: **0.91 ms**
- **Median (p50) Latency**: **0.85 ms**
- **95th Percentile (p95) Latency**: **1.31 ms**
- **Throughput**: **1,096.3 queries / second**

---

## 🛠️ Folder Structure

```
slm-command-understanding/
├── model/
│   ├── model.pt              # Saved PyTorch checkpoint weights (7.10 MB)
│   ├── vocab.json            # Vocabulary and label mappings (358 KB)
│   └── evaluation_results.txt# Complete metric evaluation report
├── code/
│   ├── model.py              # BiGRU + CRF PyTorch architecture
│   ├── vocab.py              # Vocab mapping class
│   ├── preprocessing.py      # Regex tokenizer & cleaning
│   ├── dataset.py            # Dataset loader & batch collation
│   ├── json_formatter.py     # Intent-aware post-processing & BIO span merging
│   ├── train.py              # Joint model training script
│   ├── infer.py              # Single utterance Viterbi inference script
│   ├── prepare_data.py       # Raw dataset processing script
│   └── evaluate_all_metrics.py# Comprehensive metrics evaluation suite
├── demo/
│   └── main.py               # Interactive offline CLI demo app
├── data/
│   └── processed/            # Tokenized train, dev, and test JSONL files
├── requirements.txt          # Package dependencies
└── README.md                 # Project documentation
```

---

## 🚀 Quickstart & Usage Instructions

### 1. Environment Setup
Install the python requirements:
```bash
pip install -r requirements.txt
```

### 2. Run Interactive Live Demo Application
Launch the interactive command-line interface:
```bash
python demo/main.py
```
*(Type any query like `"play a song by adele"` or `"what's the weather in mumbai this weekend"`)*

### 3. Run Single Query Inference
Execute single-utterance prediction from terminal:
```bash
python code/infer.py "play a song by adele"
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

### 4. Run Comprehensive Evaluation Suite
Compute full intent accuracy, slot F1, joint frame accuracy, confusion matrix, and latency breakdown:
```bash
python code/evaluate_all_metrics.py
```

### 5. Train Model from Scratch
To re-train the model on processed JSONL datasets:
```bash
python code/train.py
```

---

## 💡 Example Inputs & Parsed JSON Outputs

Here are real outputs generated by the offline model:

```json
// Input: "play some classic rock from 1995 on spotify"
{
  "intent": "PlayMusic",
  "slots": {
    "genre": "classic rock",
    "year": "1995",
    "service": "spotify"
  }
}

// Input: "find the movie avatar"
{
  "intent": "SearchScreeningEvent",
  "slots": {
    "movie_type": "movie",
    "movie_name": "avatar"
  }
}

// Input: "find the documentary cosmos"
{
  "intent": "SearchCreativeWork",
  "slots": {
    "object_type": "documentary",
    "object_name": "cosmos"
  }
}

// Input: "book a table for four at a chinese restaurant in new york tonight"
{
  "intent": "BookRestaurant",
  "slots": {
    "party_size_number": "four",
    "cuisine": "chinese",
    "restaurant_type": "restaurant",
    "city": "new york",
    "timeRange": "tonight"
  }
}
```

---

## 📜 License & Acknowledgments
- **Dataset**: SNIPS NLU Benchmark Dataset.
- **Frameworks**: PyTorch, `pytorch-crf`, `seqeval`, `scikit-learn`.
