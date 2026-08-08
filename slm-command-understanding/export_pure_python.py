import os
import sys
import json
import torch

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.append(SRC_DIR)

from vocab import Vocab
from model import IntentSlotModel

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
EXPORT_PATH = os.path.join(MODELS_DIR, "model_weights.json")

def export_weights_json():
    vocab_path = os.path.join(MODELS_DIR, "vocab.json")
    model_path = os.path.join(MODELS_DIR, "model.pt")

    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Missing {model_path} or {vocab_path}.")

    vocab = Vocab.load(vocab_path)
    model = IntentSlotModel(
        vocab_size=len(vocab.idx_to_token),
        num_intents=len(vocab.idx_to_intent),
        num_tags=len(vocab.idx_to_tag)
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    state = model.state_dict()
    weights_export = {}
    for key, tensor in state.items():
        weights_export[key] = tensor.detach().cpu().tolist()

    weights_export["vocab_token_to_idx"] = vocab.token_to_idx
    weights_export["vocab_idx_to_token"] = vocab.idx_to_token
    weights_export["vocab_idx_to_intent"] = vocab.idx_to_intent
    weights_export["vocab_idx_to_tag"] = vocab.idx_to_tag

    with open(EXPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(weights_export, f)

    size_mb = os.path.getsize(EXPORT_PATH) / (1024 * 1024)
    print(f"\n[SUCCESS] Pure Python model weights exported!")
    print(f"File Path : {EXPORT_PATH}")
    print(f"File Size : {size_mb:.2f} MB")

if __name__ == "__main__":
    export_weights_json()
