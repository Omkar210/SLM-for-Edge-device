import os
import sys
import json
import torch
from torch.utils.data import DataLoader
from seqeval.metrics import f1_score as seqeval_f1_score

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)

# Ensure src/ is in sys.path
sys.path.append(SRC_DIR)

from vocab import Vocab
from dataset import IntentSlotDataset, get_collate_fn
from model import IntentSlotModel

# Hyperparameters
EMBEDDING_DIM = 128
GRU_HIDDEN_DIM = 128  # 128 per direction, total 256
GRU_LAYERS = 2
DROPOUT = 0.5
BATCH_SIZE = 32
LR = 1e-3
EPOCHS = 20
LAMBDA_SLOT = 1.0

# Dynamic relative paths
DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    vocab_path = os.path.join(MODELS_DIR, "vocab.json")
    train_jsonl = os.path.join(DATA_DIR, "train.jsonl")
    dev_jsonl = os.path.join(DATA_DIR, "dev.jsonl")
    test_jsonl = os.path.join(DATA_DIR, "test.jsonl")
    
    print("Building vocabulary...")
    vocab = Vocab()
    vocab.build_vocab(train_jsonl, min_freq=1)
    vocab.save(vocab_path)
    print(f"Vocab size: {len(vocab.idx_to_token)}")
    print(f"Intents ({len(vocab.idx_to_intent)}): {vocab.idx_to_intent}")
    print(f"BIO Tags ({len(vocab.idx_to_tag)}): {vocab.idx_to_tag}")
    
    print("Loading datasets...")
    train_dataset = IntentSlotDataset(train_jsonl, vocab)
    dev_dataset = IntentSlotDataset(dev_jsonl, vocab)
    test_dataset = IntentSlotDataset(test_jsonl, vocab)
    
    collate_fn = get_collate_fn(max_len=32, pad_token_idx=0, pad_tag_idx=vocab.tag_to_idx.get("O", 0))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    model = IntentSlotModel(
        vocab_size=len(vocab.idx_to_token),
        num_intents=len(vocab.idx_to_intent),
        num_tags=len(vocab.idx_to_tag),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=GRU_HIDDEN_DIM,
        num_layers=GRU_LAYERS,
        dropout=DROPOUT
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    best_dev_slot_f1 = -1.0
    
    print("Starting training...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_intent_loss = 0.0
        total_slot_loss = 0.0
        
        for input_ids, intent_ids, tag_ids, attention_mask in train_loader:
            input_ids = input_ids.to(device)
            intent_ids = intent_ids.to(device)
            tag_ids = tag_ids.to(device)
            attention_mask = attention_mask.to(device)
            
            optimizer.zero_grad()
            loss, intent_loss, slot_nll = model.loss(
                input_ids, attention_mask, intent_ids, tag_ids, lambda_slot=LAMBDA_SLOT
            )
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_intent_loss += intent_loss.item()
            total_slot_loss += slot_nll.item()
            
        avg_loss = total_loss / len(train_loader)
        avg_intent_loss = total_intent_loss / len(train_loader)
        avg_slot_loss = total_slot_loss / len(train_loader)
        
        dev_intent_acc, dev_slot_f1 = evaluate(model, dev_loader, vocab, device)
        print(f"Epoch {epoch:02d}/{EPOCHS:02d} | Train Loss: {avg_loss:.4f} (Intent: {avg_intent_loss:.4f}, Slot: {avg_slot_loss:.4f}) | Dev Intent Acc: {dev_intent_acc:.4f} | Dev Slot F1: {dev_slot_f1:.4f}")
        
        if dev_slot_f1 > best_dev_slot_f1:
            best_dev_slot_f1 = dev_slot_f1
            checkpoint_path = os.path.join(MODELS_DIR, "model.pt")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  --> Saved new best checkpoint to {checkpoint_path}")
            
    print("\nTraining complete. Evaluating best model on test set...")
    best_model = IntentSlotModel(
        vocab_size=len(vocab.idx_to_token),
        num_intents=len(vocab.idx_to_intent),
        num_tags=len(vocab.idx_to_tag),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=GRU_HIDDEN_DIM,
        num_layers=GRU_LAYERS,
        dropout=DROPOUT
    ).to(device)
    
    best_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "model.pt")))
    test_intent_acc, test_slot_f1 = evaluate(best_model, test_loader, vocab, device)
    print(f"Test Intent Accuracy: {test_intent_acc:.4f}")
    print(f"Test Slot F1-Score: {test_slot_f1:.4f}")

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
                
                assert len(true_seq) == len(pred_seq), f"Sequence lengths mismatch: true={len(true_seq)}, pred={len(pred_seq)}"
                all_true_tags.append(true_seq)
                all_pred_tags.append(pred_seq)
                
    intent_acc = total_intent_correct / total_samples
    slot_f1 = seqeval_f1_score(all_true_tags, all_pred_tags)
    return intent_acc, slot_f1

if __name__ == "__main__":
    main()
