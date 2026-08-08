import os
import sys
import json
import torch
import torch.nn as nn

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.append(SRC_DIR)

from vocab import Vocab
from model import IntentSlotModel

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
MOBILE_PTL_PATH = os.path.join(MODELS_DIR, "slm_mobile.ptl")

class IntentSlotMobileModel(nn.Module):
    """
    Mobile-optimized TorchScript wrapper.
    Directly predicts intent_logits and slot_emissions for PyTorch Mobile / Android / iOS.
    """
    def __init__(self, base_model):
        super().__init__()
        self.embedding = base_model.embedding
        self.gru = base_model.gru
        self.intent_classifier = base_model.intent_classifier
        self.slot_classifier = base_model.slot_classifier

    def forward(self, input_ids):
        emb = self.embedding(input_ids)
        out, hn = self.gru(emb)
        intent_repr = torch.cat([hn[-2], hn[-1]], dim=-1)
        intent_logits = self.intent_classifier(intent_repr)
        slot_emissions = self.slot_classifier(out)
        return intent_logits, slot_emissions

def export_mobile_ptl():
    vocab_path = os.path.join(MODELS_DIR, "vocab.json")
    model_path = os.path.join(MODELS_DIR, "model.pt")

    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Missing {model_path} or {vocab_path}.")

    vocab = Vocab.load(vocab_path)
    base_model = IntentSlotModel(
        vocab_size=len(vocab.idx_to_token),
        num_intents=len(vocab.idx_to_intent),
        num_tags=len(vocab.idx_to_tag)
    )
    base_model.load_state_dict(torch.load(model_path, map_location="cpu"))
    base_model.eval()

    mobile_wrapper = IntentSlotMobileModel(base_model)
    mobile_wrapper.eval()

    print(f"Exporting PyTorch Mobile Lite model to {MOBILE_PTL_PATH}...")
    dummy_input = torch.randint(0, len(vocab.idx_to_token), (1, 32), dtype=torch.long)
    traced_model = torch.jit.trace(mobile_wrapper, dummy_input)

    from torch.utils.mobile_optimizer import optimize_for_mobile
    optimized_mobile_model = optimize_for_mobile(traced_model)
    optimized_mobile_model._save_for_lite_interpreter(MOBILE_PTL_PATH)

    size_mb = os.path.getsize(MOBILE_PTL_PATH) / (1024 * 1024)
    print(f"\n[SUCCESS] Single Mobile Model file generated successfully!")
    print(f"File Path : {MOBILE_PTL_PATH}")
    print(f"File Size : {size_mb:.2f} MB")

if __name__ == "__main__":
    export_mobile_ptl()
