"""
=============================================================================
  Joint Intent Classification + Slot Filling  —  GPU Training Script
  Architecture: Embedding -> BiGRU -> Intent Softmax + Slot CRF
  Dataset:      SNIPS NLU (7 intents, BIO slot tags)
=============================================================================
USAGE (on GPU server):
  1. Upload this file + data/ directory containing:
       data/processed/train.jsonl
       data/processed/dev.jsonl
       data/processed/test.jsonl

  2. Install dependencies:
       pip install -r requirements_gpu.txt
     OR just:
       pip install torch pytorch-crf seqeval scikit-learn

  3. Run:
       python train_gpu.py

  4. Outputs (in ./output/ directory):
       vocab.json        — token/intent/tag mappings
       model_best.pt     — best PyTorch state dict (by dev Slot F1)
       model_best.pkl    — same weights in pickle format
       sweep_results.json— all config results table

  5. Copy model_best.pt and vocab.json back to local machine for inference.
=============================================================================
"""

import os
import sys
import json
import re
import pickle
import shutil
import collections
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from torchcrf import CRF
from seqeval.metrics import f1_score as seqeval_f1_score

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  (edit if your data is in a different location)
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = "./data/processed"
OUTPUT_DIR = "./output"

# ─────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETER SWEEP CONFIGS
# Best regularization found from baseline run analysis.
# All configs use:  CosineAnnealingLR, gradient clipping, early stopping
# ─────────────────────────────────────────────────────────────────────────────
CONFIGS = [
    {
        "name":          "dropout0.3_nowd",
        "dropout":       0.3,
        "weight_decay":  0.0,
        "lr":            1e-3,
        "embedding_dim": 128,
        "hidden_dim":    128,
        "num_layers":    2,
    },
    {
        "name":          "dropout0.4_wd1e-4",
        "dropout":       0.4,
        "weight_decay":  1e-4,
        "lr":            1e-3,
        "embedding_dim": 128,
        "hidden_dim":    128,
        "num_layers":    2,
    },
    {
        "name":          "dropout0.5_wd1e-4",
        "dropout":       0.5,
        "weight_decay":  1e-4,
        "lr":            1e-3,
        "embedding_dim": 128,
        "hidden_dim":    128,
        "num_layers":    2,
    },
    {
        "name":          "dropout0.4_wd1e-3",
        "dropout":       0.4,
        "weight_decay":  1e-3,
        "lr":            1e-3,
        "embedding_dim": 128,
        "hidden_dim":    128,
        "num_layers":    2,
    },
    {
        "name":          "dropout0.5_wd1e-3_lr5e-4",
        "dropout":       0.5,
        "weight_decay":  1e-3,
        "lr":            5e-4,
        "embedding_dim": 128,
        "hidden_dim":    128,
        "num_layers":    2,
    },
    {
        "name":          "dropout0.45_wd5e-4_larger",
        "dropout":       0.45,
        "weight_decay":  5e-4,
        "lr":            1e-3,
        "embedding_dim": 256,   # larger embedding on GPU
        "hidden_dim":    256,   # larger hidden dim on GPU
        "num_layers":    2,
    },
]

MAX_LEN            = 32
BATCH_SIZE         = 64       # larger batch on GPU
EPOCHS             = 40
EARLY_STOP_PATIENCE= 8
REQUIRE_GPU        = True   # Set False only for local CPU debugging
LAMBDA_SLOT        = 1.0


# ═════════════════════════════════════════════════════════════════════════════
# 1. TOKENIZER
# ═════════════════════════════════════════════════════════════════════════════
def tokenize(text):
    tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", text.lower())
    return [t for t in tokens if t.strip()]


# ═════════════════════════════════════════════════════════════════════════════
# 2. VOCABULARY
# ═════════════════════════════════════════════════════════════════════════════
class Vocab:
    def __init__(self):
        self.token_to_idx  = {"<pad>": 0, "<unk>": 1}
        self.idx_to_token  = ["<pad>", "<unk>"]
        self.intent_to_idx = {}
        self.idx_to_intent = []
        self.tag_to_idx    = {}
        self.idx_to_tag    = []

    def build_vocab(self, train_jsonl_path, min_freq=1):
        token_counts = collections.Counter()
        intents, tags = set(), set()
        with open(train_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                token_counts.update(item["tokens"])
                intents.add(item["intent"])
                tags.update(item["bio_tags"])
        for token, count in token_counts.items():
            if count >= min_freq and token not in self.token_to_idx:
                self.token_to_idx[token] = len(self.idx_to_token)
                self.idx_to_token.append(token)
        for intent in sorted(intents):
            if intent not in self.intent_to_idx:
                self.intent_to_idx[intent] = len(self.idx_to_intent)
                self.idx_to_intent.append(intent)
        for tag in sorted(tags):
            if tag not in self.tag_to_idx:
                self.tag_to_idx[tag] = len(self.idx_to_tag)
                self.idx_to_tag.append(tag)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "token_to_idx":  self.token_to_idx,
                "idx_to_token":  self.idx_to_token,
                "intent_to_idx": self.intent_to_idx,
                "idx_to_intent": self.idx_to_intent,
                "tag_to_idx":    self.tag_to_idx,
                "idx_to_tag":    self.idx_to_tag,
            }, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        v = cls()
        v.token_to_idx  = d["token_to_idx"]
        v.idx_to_token  = d["idx_to_token"]
        v.intent_to_idx = d["intent_to_idx"]
        v.idx_to_intent = d["idx_to_intent"]
        v.tag_to_idx    = d["tag_to_idx"]
        v.idx_to_tag    = d["idx_to_tag"]
        return v

    def encode_tokens(self, tokens):
        return [self.token_to_idx.get(t, 1) for t in tokens]

    def encode_tags(self, tags):
        return [self.tag_to_idx.get(t, self.tag_to_idx.get("O", 0)) for t in tags]

    def encode_intent(self, intent):
        return self.intent_to_idx[intent]


# ═════════════════════════════════════════════════════════════════════════════
# 3. DATASET
# ═════════════════════════════════════════════════════════════════════════════
class IntentSlotDataset(Dataset):
    def __init__(self, jsonl_path, vocab):
        self.examples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                self.examples.append((
                    vocab.encode_tokens(item["tokens"]),
                    vocab.encode_intent(item["intent"]),
                    vocab.encode_tags(item["bio_tags"]),
                ))

    def __len__(self):  return len(self.examples)
    def __getitem__(self, i): return self.examples[i]


def get_collate_fn(max_len=32, pad_tok=0, pad_tag=0):
    def collate(batch):
        ids, intents, tags, masks = [], [], [], []
        for tok_ids, intent, tag_ids in batch:
            n = min(len(tok_ids), max_len)
            p = max_len - n
            ids.append(tok_ids[:n]  + [pad_tok] * p)
            tags.append(tag_ids[:n] + [pad_tag] * p)
            intents.append(intent)
            masks.append([True]*n + [False]*p)
        return (
            torch.tensor(ids,     dtype=torch.long),
            torch.tensor(intents, dtype=torch.long),
            torch.tensor(tags,    dtype=torch.long),
            torch.tensor(masks,   dtype=torch.bool),
        )
    return collate


# ═════════════════════════════════════════════════════════════════════════════
# 4. MODEL
# ═════════════════════════════════════════════════════════════════════════════
class IntentSlotModel(nn.Module):
    def __init__(self, vocab_size, num_intents, num_tags,
                 embedding_dim=128, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            embedding_dim, hidden_dim, num_layers=num_layers,
            bidirectional=True, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.intent_classifier = nn.Linear(2 * hidden_dim, num_intents)
        self.slot_classifier   = nn.Linear(2 * hidden_dim, num_tags)
        self.crf               = CRF(num_tags, batch_first=True)

    def forward(self, input_ids, attention_mask):
        emb     = self.dropout(self.embedding(input_ids))
        out, hn = self.gru(emb)
        out     = self.dropout(out)
        intent_repr   = torch.cat([hn[-2], hn[-1]], dim=-1)
        intent_logits = self.intent_classifier(intent_repr)
        slot_emissions= self.slot_classifier(out)
        return intent_logits, slot_emissions

    def loss(self, input_ids, mask, intent_labels, tag_ids, lam=1.0):
        intent_logits, emissions = self.forward(input_ids, mask)
        intent_loss = nn.CrossEntropyLoss()(intent_logits, intent_labels)
        slot_nll    = -self.crf(emissions, tag_ids, mask=mask, reduction="mean")
        return intent_loss + lam * slot_nll, intent_loss, slot_nll

    def decode(self, emissions, mask):
        return self.crf.decode(emissions, mask=mask)


# ═════════════════════════════════════════════════════════════════════════════
# 5. EVALUATE
# ═════════════════════════════════════════════════════════════════════════════
def evaluate(model, loader, vocab, device):
    model.eval()
    correct, total = 0, 0
    true_tags, pred_tags = [], []
    with torch.no_grad():
        for ids, intents, tags, mask in loader:
            ids, intents, tags, mask = (
                ids.to(device), intents.to(device),
                tags.to(device), mask.to(device),
            )
            logits, emissions = model(ids, mask)
            correct += (logits.argmax(-1) == intents).sum().item()
            total   += intents.size(0)
            decoded  = model.decode(emissions, mask)
            for i in range(len(tags)):
                n = mask[i].sum().item()
                true_tags.append([vocab.idx_to_tag[x] for x in tags[i][:n].tolist()])
                pred_tags.append([vocab.idx_to_tag[x] for x in decoded[i]])
    return correct / total, seqeval_f1_score(true_tags, pred_tags)


# ═════════════════════════════════════════════════════════════════════════════
# 6. TRAIN ONE CONFIG
# ═════════════════════════════════════════════════════════════════════════════
def train_config(cfg, vocab, train_loader, dev_loader, test_loader, device, out_dir):
    print(f"\n{'='*70}")
    print(f"  Config : {cfg['name']}")
    print(f"  dropout={cfg['dropout']}  weight_decay={cfg['weight_decay']}  lr={cfg['lr']}")
    print(f"  embed_dim={cfg['embedding_dim']}  hidden_dim={cfg['hidden_dim']}")
    print(f"{'='*70}")
    sys.stdout.flush()

    model = IntentSlotModel(
        vocab_size    = len(vocab.idx_to_token),
        num_intents   = len(vocab.idx_to_intent),
        num_tags      = len(vocab.idx_to_tag),
        embedding_dim = cfg["embedding_dim"],
        hidden_dim    = cfg["hidden_dim"],
        num_layers    = cfg["num_layers"],
        dropout       = cfg["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5
    )

    best_dev_f1    = -1.0
    ckpt_path      = os.path.join(out_dir, f"ckpt_{cfg['name']}.pt")
    patience       = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for ids, intents, tags, mask in train_loader:
            ids, intents, tags, mask = (
                ids.to(device), intents.to(device),
                tags.to(device), mask.to(device),
            )
            optimizer.zero_grad()
            loss, _, _ = model.loss(ids, mask, intents, tags, lam=LAMBDA_SLOT)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        tr_int, tr_slot = evaluate(model, train_loader, vocab, device)
        dv_int, dv_slot = evaluate(model, dev_loader,   vocab, device)

        tag = ""
        if dv_slot > best_dev_f1:
            best_dev_f1 = dv_slot
            torch.save(model.state_dict(), ckpt_path)
            tag = " << BEST"
            patience = 0
        else:
            patience += 1

        print(
            f"  E{epoch:02d}/{EPOCHS} loss={avg_loss:.4f} | "
            f"Train Int={tr_int:.4f} SlotF1={tr_slot:.4f} | "
            f"Dev   Int={dv_int:.4f} SlotF1={dv_slot:.4f}{tag}"
        )
        sys.stdout.flush()

        if patience >= EARLY_STOP_PATIENCE:
            print(f"  Early stop at epoch {epoch}.")
            break

    # ── Final test evaluation ──────────────────────────────────────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    tr_int,   tr_slot = evaluate(model, train_loader, vocab, device)
    test_int, test_slot = evaluate(model, test_loader, vocab, device)

    result = {
        "config":          cfg["name"],
        "train_intent_acc":round(tr_int,   4),
        "train_slot_f1":   round(tr_slot,  4),
        "test_intent_acc": round(test_int,  4),
        "test_slot_f1":    round(test_slot, 4),
        "intent_gap":      round(tr_int   - test_int,  4),
        "slot_f1_gap":     round(tr_slot  - test_slot, 4),
        "checkpoint":      ckpt_path,
    }
    print(f"\n  *** [{cfg['name']}] FINAL RESULTS ***")
    print(f"  Train : Intent={tr_int:.4f}  SlotF1={tr_slot:.4f}")
    print(f"  Test  : Intent={test_int:.4f}  SlotF1={test_slot:.4f}")
    print(f"  Gap   : Intent={result['intent_gap']:.4f}  SlotF1={result['slot_f1_gap']:.4f}")
    sys.stdout.flush()
    return result


# ═════════════════════════════════════════════════════════════════════════════
# 7. MAIN
# ═════════════════════════════════════════════════════════════════════════════
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_path = os.path.join(DATA_DIR, "train.jsonl")
    dev_path   = os.path.join(DATA_DIR, "dev.jsonl")
    test_path  = os.path.join(DATA_DIR, "test.jsonl")

    for p in [train_path, dev_path, test_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing data file: {p}\n"
                "Upload the data/processed/ directory alongside this script."
            )

    # ── Vocab ────────────────────────────────────────────────────────────────
    vocab_path = os.path.join(OUTPUT_DIR, "vocab.json")
    print("Building vocabulary ...")
    vocab = Vocab()
    vocab.build_vocab(train_path, min_freq=1)
    vocab.save(vocab_path)
    print(f"  Vocab size : {len(vocab.idx_to_token)}")
    print(f"  Intents    : {vocab.idx_to_intent}")
    print(f"  BIO tags   : {len(vocab.idx_to_tag)}")
    sys.stdout.flush()

    # ── DataLoaders ──────────────────────────────────────────────────────────
    pad_tag    = vocab.tag_to_idx.get("O", 0)
    collate_fn = get_collate_fn(MAX_LEN, pad_tok=0, pad_tag=pad_tag)

    train_loader = DataLoader(
        IntentSlotDataset(train_path, vocab),
        batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn
    )
    dev_loader = DataLoader(
        IntentSlotDataset(dev_path, vocab),
        batch_size=BATCH_SIZE*2, shuffle=False, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        IntentSlotDataset(test_path, vocab),
        batch_size=BATCH_SIZE*2, shuffle=False, collate_fn=collate_fn
    )

    # ── Strict GPU check ─────────────────────────────────────────────────────
    if REQUIRE_GPU and not torch.cuda.is_available():
        print("[ERROR] No CUDA GPU detected. This script requires a GPU.")
        print("        Possible fixes:")
        print("          1. Confirm you are on the correct GPU node.")
        print("          2. Run: nvidia-smi   to verify GPU visibility.")
        print("          3. Reinstall PyTorch with CUDA support:")
        print("             pip install torch --index-url https://download.pytorch.org/whl/cu121")
        print("        To run on CPU for debugging, set REQUIRE_GPU=False at top of script.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
        print(f"  Memory : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"  CUDA   : {torch.version.cuda}")
        # Ensure all tensors created with torch.cuda.* use GPU 0 by default
        torch.cuda.set_device(0)
    sys.stdout.flush()

    # ── Sweep ────────────────────────────────────────────────────────────────
    all_results = []
    for cfg in CONFIGS:
        result = train_config(cfg, vocab, train_loader, dev_loader, test_loader,
                              device, OUTPUT_DIR)
        all_results.append(result)

    # ── Summary table ────────────────────────────────────────────────────────
    print("\n" + "="*100)
    print(f"{'Config':<35} {'TrInt':>7} {'TsInt':>7} {'IntGap':>8} "
          f"{'TrSlot':>8} {'TsSlot':>8} {'SlotGap':>9}")
    print("="*100)
    for r in all_results:
        print(
            f"{r['config']:<35} {r['train_intent_acc']:>7.4f} {r['test_intent_acc']:>7.4f} "
            f"{r['intent_gap']:>8.4f} {r['train_slot_f1']:>8.4f} "
            f"{r['test_slot_f1']:>8.4f} {r['slot_f1_gap']:>9.4f}"
        )
    sys.stdout.flush()

    # ── Pick best by smallest slot F1 gap ────────────────────────────────────
    best = min(all_results, key=lambda x: x["slot_f1_gap"])
    print(f"\nBest config (smallest Slot F1 gap): '{best['config']}'")
    print(f"  Train Slot F1 = {best['train_slot_f1']:.4f}")
    print(f"  Test  Slot F1 = {best['test_slot_f1']:.4f}")
    print(f"  Gap           = {best['slot_f1_gap']:.4f}")

    # ── Save best as model_best.pt  ──────────────────────────────────────────
    best_pt_path  = os.path.join(OUTPUT_DIR, "model_best.pt")
    best_pkl_path = os.path.join(OUTPUT_DIR, "model_best.pkl")
    shutil.copy(best["checkpoint"], best_pt_path)
    print(f"\nSaved best PyTorch state dict -> {best_pt_path}")

    # ── Also save as pickle  ─────────────────────────────────────────────────
    cfg_best = next(c for c in CONFIGS if c["name"] == best["config"])
    best_model = IntentSlotModel(
        vocab_size    = len(vocab.idx_to_token),
        num_intents   = len(vocab.idx_to_intent),
        num_tags      = len(vocab.idx_to_tag),
        embedding_dim = cfg_best["embedding_dim"],
        hidden_dim    = cfg_best["hidden_dim"],
        num_layers    = cfg_best["num_layers"],
        dropout       = cfg_best["dropout"],
    )
    best_model.load_state_dict(
        torch.load(best_pt_path, map_location="cpu")
    )
    pkl_payload = {
        "model_state_dict":  best_model.state_dict(),
        "model_config":      cfg_best,
        "vocab_token_to_idx": vocab.token_to_idx,
        "vocab_idx_to_token": vocab.idx_to_token,
        "vocab_intent_to_idx":vocab.intent_to_idx,
        "vocab_idx_to_intent":vocab.idx_to_intent,
        "vocab_tag_to_idx":   vocab.tag_to_idx,
        "vocab_idx_to_tag":   vocab.idx_to_tag,
        "test_intent_acc":    best["test_intent_acc"],
        "test_slot_f1":       best["test_slot_f1"],
    }
    with open(best_pkl_path, "wb") as f:
        pickle.dump(pkl_payload, f)
    print(f"Saved best pickle bundle       -> {best_pkl_path}")

    # ── Save all results JSON ────────────────────────────────────────────────
    results_path = os.path.join(OUTPUT_DIR, "sweep_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved sweep results            -> {results_path}")
    print("\nDone. Download output/ folder from the GPU server.")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
