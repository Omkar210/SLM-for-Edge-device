import os
import sys
import time
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
from seqeval.metrics import classification_report as seqeval_report, precision_score, recall_score, f1_score, accuracy_score as seqeval_acc

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
sys.path.append(SRC_DIR)

from vocab import Vocab
from dataset import IntentSlotDataset, get_collate_fn
from model import IntentSlotModel

# Dynamic relative paths
MODELS_DIR = os.path.join(ROOT_DIR, "models")
DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
OUTPUT_FILE = os.path.join(MODELS_DIR, "evaluation_results.txt")

def run_evaluation():
    vocab_path = os.path.join(MODELS_DIR, "vocab.json")
    model_path = os.path.join(MODELS_DIR, "model.pt")
    test_jsonl = os.path.join(DATA_DIR, "test.jsonl")

    vocab = Vocab.load(vocab_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = IntentSlotModel(
        vocab_size=len(vocab.idx_to_token),
        num_intents=len(vocab.idx_to_intent),
        num_tags=len(vocab.idx_to_tag)
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    test_dataset = IntentSlotDataset(test_jsonl, vocab)
    collate_fn = get_collate_fn(max_len=32, pad_token_idx=0, pad_tag_idx=vocab.tag_to_idx.get("O", 0))
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)

    true_intents = []
    pred_intents = []

    all_true_tags = []
    all_pred_tags = []

    exact_sentence_matches = 0
    total_sentences = 0

    latencies = []

    with torch.no_grad():
        for input_ids, intent_ids, tag_ids, attention_mask in test_loader:
            input_ids = input_ids.to(device)
            intent_ids = intent_ids.to(device)
            tag_ids = tag_ids.to(device)
            attention_mask = attention_mask.to(device)

            start_t = time.time()
            intent_logits, slot_emissions = model(input_ids, attention_mask)
            decoded_tags = model.decode(slot_emissions, attention_mask)
            elapsed = (time.time() - start_t) * 1000.0 / input_ids.size(0)

            for b in range(input_ids.size(0)):
                latencies.append(elapsed)

            intent_preds = intent_logits.argmax(dim=-1).cpu().numpy()
            intent_trues = intent_ids.cpu().numpy()

            true_intents.extend(intent_trues)
            pred_intents.extend(intent_preds)

            for i in range(len(tag_ids)):
                active_len = attention_mask[i].sum().item()
                t_seq = [vocab.idx_to_tag[idx] for idx in tag_ids[i][:active_len].tolist()]
                p_seq = [vocab.idx_to_tag[idx] for idx in decoded_tags[i]]

                all_true_tags.append(t_seq)
                all_pred_tags.append(p_seq)

                # Sentence-level exact match
                intent_match = (intent_trues[i] == intent_preds[i])
                tags_match = (t_seq == p_seq)
                if intent_match and tags_match:
                    exact_sentence_matches += 1
                total_sentences += 1

    intent_acc = accuracy_score(true_intents, pred_intents)
    intent_prec_macro, intent_rec_macro, intent_f1_macro, _ = precision_recall_fscore_support(
        true_intents, pred_intents, average="macro"
    )
    intent_prec_weighted, intent_rec_weighted, intent_f1_weighted, _ = precision_recall_fscore_support(
        true_intents, pred_intents, average="weighted"
    )

    intent_clf_report = classification_report(
        true_intents, pred_intents, target_names=vocab.idx_to_intent, digits=4
    )
    intent_cm = confusion_matrix(true_intents, pred_intents)

    slot_prec = precision_score(all_true_tags, all_pred_tags)
    slot_rec = recall_score(all_true_tags, all_pred_tags)
    slot_f1 = f1_score(all_true_tags, all_pred_tags)
    slot_token_acc = seqeval_acc(all_true_tags, all_pred_tags)
    slot_report_str = seqeval_report(all_true_tags, all_pred_tags, digits=4)

    sentence_acc = exact_sentence_matches / total_sentences

    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    vocab_size_kb = os.path.getsize(vocab_path) / 1024

    mean_lat = np.mean(latencies)
    p50_lat = np.percentile(latencies, 50)
    p95_lat = np.percentile(latencies, 95)
    p99_lat = np.percentile(latencies, 99)
    throughput = 1000.0 / mean_lat

    report = []
    report.append("================================================================================")
    report.append("          COMPREHENSIVE NLU MODEL EVALUATION SUITE RESULTS")
    report.append("================================================================================")
    report.append(f"Model File: {model_path} ({model_size_mb:.2f} MB)")
    report.append(f"Vocab File: {vocab_path} ({vocab_size_kb:.2f} KB)")
    report.append(f"Test Set Size: {total_sentences} examples")
    report.append(f"Device Used: {device.type.upper()}")
    report.append("")

    report.append("1. INTENT CLASSIFICATION METRICS")
    report.append("--------------------------------------------------------------------------------")
    report.append(f"Overall Intent Accuracy : {intent_acc * 100:.2f}% ({intent_acc:.4f})")
    report.append(f"Macro Precision         : {intent_prec_macro * 100:.2f}%")
    report.append(f"Macro Recall            : {intent_rec_macro * 100:.2f}%")
    report.append(f"Macro F1-Score          : {intent_f1_macro * 100:.2f}%")
    report.append(f"Weighted F1-Score       : {intent_f1_weighted * 100:.2f}%")
    report.append("")
    report.append("Per-Class Intent Classification Report:")
    report.append(intent_clf_report)
    report.append("Intent Confusion Matrix (Rows=True, Cols=Pred):")
    report.append(np.array2string(intent_cm, separator=", "))
    report.append("")

    report.append("2. SLOT FILLING (SEQUENCE LABELING) METRICS")
    report.append("--------------------------------------------------------------------------------")
    report.append(f"Span-Level Precision    : {slot_prec * 100:.2f}% ({slot_prec:.4f})")
    report.append(f"Span-Level Recall       : {slot_rec * 100:.2f}% ({slot_rec:.4f})")
    report.append(f"Span-Level F1-Score     : {slot_f1 * 100:.2f}% ({slot_f1:.4f})")
    report.append(f"Token-Level BIO Accuracy: {slot_token_acc * 100:.2f}% ({slot_token_acc:.4f})")
    report.append("")
    report.append("Per-Slot Entity Classification Report (seqeval):")
    report.append(slot_report_str)
    report.append("")

    report.append("3. JOINT SENTENCE-LEVEL (FRAME) METRICS")
    report.append("--------------------------------------------------------------------------------")
    report.append(f"Exact Sentence Match Acc : {sentence_acc * 100:.2f}% ({exact_sentence_matches}/{total_sentences})")
    report.append("(Requires 100% exact match on BOTH intent AND all BIO slot tags per utterance)")
    report.append("")

    report.append("4. LATENCY & THROUGHPUT OPERATIONAL METRICS")
    report.append("--------------------------------------------------------------------------------")
    report.append(f"Mean Latency per Query  : {mean_lat:.2f} ms")
    report.append(f"Median (p50) Latency    : {p50_lat:.2f} ms")
    report.append(f"95th Percentile (p95)   : {p95_lat:.2f} ms")
    report.append(f"99th Percentile (p99)   : {p99_lat:.2f} ms")
    report.append(f"Model Throughput        : {throughput:.1f} queries/sec")
    report.append("================================================================================")

    output_text = "\n".join(report)
    print(output_text)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(output_text)

    print(f"\nFull evaluation report saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    run_evaluation()
