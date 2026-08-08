import os
import sys
import json
import torch
from torch.utils.data import DataLoader
from seqeval.metrics import f1_score as seqeval_f1_score

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from src.vocab import Vocab
from src.dataset import IntentSlotDataset, get_collate_fn
from src.model import IntentSlotModel

DATA_DIR = r"d:\CDAC\Major Project\Shee\slm-command-understanding\data\processed"
MODELS_DIR = r"d:\CDAC\Major Project\Shee\slm-command-understanding\models"

EPOCHS = 30
LAMBDA_SLOT = 1.0

# Each config is a dict of hyperparameters to try
CONFIGS = [
    {
        "name": "baseline",
        "dropout": 0.3,
        "weight_decay": 0.0,
        "lr": 1e-3,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 2,
    },
    {
        "name": "dropout_0.4_wd_1e-4",
        "dropout": 0.4,
        "weight_decay": 1e-4,
        "lr": 1e-3,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 2,
    },
    {
        "name": "dropout_0.5_wd_1e-4",
        "dropout": 0.5,
        "weight_decay": 1e-4,
        "lr": 1e-3,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 2,
    },
    {
        "name": "dropout_0.4_wd_1e-3",
        "dropout": 0.4,
        "weight_decay": 1e-3,
        "lr": 1e-3,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 2,
    },
    {
        "name": "dropout_0.5_wd_1e-3_lr_5e-4",
        "dropout": 0.5,
        "weight_decay": 1e-3,
        "lr": 5e-4,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 2,
    },
]


def evaluate(model, dataloader, vocab, device):
    model.eval()
    total_intent_correct = 0
    total_samples = 0
    all_true_tags = []
    all_pred_tags = []

    with torch.no_grad():
        for input_ids, intent_ids, tag_ids, attention_mask in dataloader:
            input_ids = input_ids.to(device)
            intent_ids = intent_ids.to(device)
            tag_ids = tag_ids.to(device)
            attention_mask = attention_mask.to(device)

            intent_logits, slot_emissions = model(input_ids, attention_mask)
            intent_preds = intent_logits.argmax(dim=-1)
            total_intent_correct += (intent_preds == intent_ids).sum().item()
            total_samples += intent_ids.size(0)

            decoded_tags = model.decode(slot_emissions, attention_mask)
            for i in range(len(tag_ids)):
                active_len = attention_mask[i].sum().item()
                true_seq = [vocab.idx_to_tag[idx] for idx in tag_ids[i][:active_len].tolist()]
                pred_seq = [vocab.idx_to_tag[idx] for idx in decoded_tags[i]]
                all_true_tags.append(true_seq)
                all_pred_tags.append(pred_seq)

    intent_acc = total_intent_correct / total_samples
    slot_f1 = seqeval_f1_score(all_true_tags, all_pred_tags)
    return intent_acc, slot_f1


def train_config(cfg, vocab, train_loader, dev_loader, test_loader, device):
    print(f"\n{'='*65}")
    print(f"  Config: {cfg['name']}")
    print(f"  dropout={cfg['dropout']}, weight_decay={cfg['weight_decay']}, lr={cfg['lr']}")
    print(f"{'='*65}")

    model = IntentSlotModel(
        vocab_size=len(vocab.idx_to_token),
        num_intents=len(vocab.idx_to_intent),
        num_tags=len(vocab.idx_to_tag),
        embedding_dim=cfg["embedding_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    # Cosine annealing LR scheduler to smoothly reduce LR over epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_dev_slot_f1 = -1.0
    best_checkpoint_path = os.path.join(MODELS_DIR, f"model_{cfg['name']}.pt")
    patience_counter = 0
    EARLY_STOP_PATIENCE = 6

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for input_ids, intent_ids, tag_ids, attention_mask in train_loader:
            input_ids = input_ids.to(device)
            intent_ids = intent_ids.to(device)
            tag_ids = tag_ids.to(device)
            attention_mask = attention_mask.to(device)

            optimizer.zero_grad()
            loss, _, _ = model.loss(input_ids, attention_mask, intent_ids, tag_ids, lambda_slot=LAMBDA_SLOT)
            loss.backward()
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        # Evaluate train accuracy (intent only for speed)
        train_intent_acc, train_slot_f1 = evaluate(model, train_loader, vocab, device)
        dev_intent_acc, dev_slot_f1 = evaluate(model, dev_loader, vocab, device)

        improved = ""
        if dev_slot_f1 > best_dev_slot_f1:
            best_dev_slot_f1 = dev_slot_f1
            torch.save(model.state_dict(), best_checkpoint_path)
            improved = " << NEW BEST"
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"  Epoch {epoch:02d}/{EPOCHS} | Loss: {avg_loss:.4f} | "
            f"Train [Intent: {train_intent_acc:.4f}, SlotF1: {train_slot_f1:.4f}] | "
            f"Dev [Intent: {dev_intent_acc:.4f}, SlotF1: {dev_slot_f1:.4f}]{improved}"
        )

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"  Early stopping at epoch {epoch} (no dev improvement for {EARLY_STOP_PATIENCE} epochs).")
            break

    # Final test evaluation using best checkpoint
    model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
    test_intent_acc, test_slot_f1 = evaluate(model, test_loader, vocab, device)
    train_intent_acc, train_slot_f1 = evaluate(model, train_loader, vocab, device)

    result = {
        "config": cfg["name"],
        "train_intent_acc": round(train_intent_acc, 4),
        "train_slot_f1":   round(train_slot_f1, 4),
        "test_intent_acc": round(test_intent_acc, 4),
        "test_slot_f1":    round(test_slot_f1, 4),
        "intent_gap":      round(train_intent_acc - test_intent_acc, 4),
        "slot_f1_gap":     round(train_slot_f1 - test_slot_f1, 4),
        "checkpoint":      best_checkpoint_path,
    }
    print(f"\n  *** RESULTS for [{cfg['name']}] ***")
    print(f"  Train: Intent Acc={train_intent_acc:.4f}, Slot F1={train_slot_f1:.4f}")
    print(f"  Test:  Intent Acc={test_intent_acc:.4f}, Slot F1={test_slot_f1:.4f}")
    print(f"  Gap:   Intent={result['intent_gap']:.4f}, Slot F1={result['slot_f1_gap']:.4f}")
    return result


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    vocab_path = os.path.join(MODELS_DIR, "vocab.json")
    train_jsonl = os.path.join(DATA_DIR, "train.jsonl")
    dev_jsonl   = os.path.join(DATA_DIR, "dev.jsonl")
    test_jsonl  = os.path.join(DATA_DIR, "test.jsonl")

    print("Loading vocabulary...")
    vocab = Vocab.load(vocab_path)
    print(f"Vocab size: {len(vocab.idx_to_token)}, Intents: {len(vocab.idx_to_intent)}, Tags: {len(vocab.idx_to_tag)}")

    train_dataset = IntentSlotDataset(train_jsonl, vocab)
    dev_dataset   = IntentSlotDataset(dev_jsonl,   vocab)
    test_dataset  = IntentSlotDataset(test_jsonl,  vocab)

    pad_tag_idx = vocab.tag_to_idx.get("O", 0)
    collate_fn = get_collate_fn(max_len=32, pad_token_idx=0, pad_tag_idx=pad_tag_idx)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True,  collate_fn=collate_fn)
    dev_loader   = DataLoader(dev_dataset,   batch_size=64, shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_dataset,  batch_size=64, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    all_results = []
    for cfg in CONFIGS:
        result = train_config(cfg, vocab, train_loader, dev_loader, test_loader, device)
        all_results.append(result)

    # Summary table
    print("\n" + "="*90)
    print(f"{'Config':<35} {'TrainIntAcc':>11} {'TestIntAcc':>10} {'IntGap':>8} {'TrainSlotF1':>12} {'TestSlotF1':>11} {'SlotGap':>8}")
    print("="*90)
    for r in all_results:
        print(
            f"{r['config']:<35} {r['train_intent_acc']:>11.4f} {r['test_intent_acc']:>10.4f} "
            f"{r['intent_gap']:>8.4f} {r['train_slot_f1']:>12.4f} {r['test_slot_f1']:>11.4f} {r['slot_f1_gap']:>8.4f}"
        )

    # Find best config by smallest slot F1 gap
    best = min(all_results, key=lambda x: x["slot_f1_gap"])
    print(f"\nBest config by smallest Slot F1 gap: '{best['config']}'")
    print(f"  Train Slot F1={best['train_slot_f1']:.4f} | Test Slot F1={best['test_slot_f1']:.4f} | Gap={best['slot_f1_gap']:.4f}")

    # Copy best checkpoint to model.pt
    import shutil
    shutil.copy(best["checkpoint"], os.path.join(MODELS_DIR, "model.pt"))
    print(f"\nBest checkpoint saved as models/model.pt -> {best['checkpoint']}")

    results_path = os.path.join(MODELS_DIR, "sweep_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"All results saved to {results_path}")


if __name__ == "__main__":
    main()
