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
ONNX_OUTPUT_PATH = os.path.join(MODELS_DIR, "model.onnx")

class IntentSlotONNXModel(nn.Module):
    """
    ONNX-friendly wrapper around IntentSlotModel.
    Exports PyTorch Embedding + BiGRU + Dual Linear Projections into an ONNX graph.
    """
    def __init__(self, base_model):
        super().__init__()
        self.embedding = base_model.embedding
        self.gru = base_model.gru
        self.intent_classifier = base_model.intent_classifier
        self.slot_classifier = base_model.slot_classifier

    def forward(self, input_ids, attention_mask):
        emb = self.embedding(input_ids)
        out, hn = self.gru(emb)
        intent_repr = torch.cat([hn[-2], hn[-1]], dim=-1)
        intent_logits = self.intent_classifier(intent_repr)
        slot_emissions = self.slot_classifier(out)
        return intent_logits, slot_emissions

def export_to_onnx():
    vocab_path = os.path.join(MODELS_DIR, "vocab.json")
    model_path = os.path.join(MODELS_DIR, "model.pt")

    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Missing {model_path} or {vocab_path}. Ensure model is trained.")

    vocab = Vocab.load(vocab_path)
    base_model = IntentSlotModel(
        vocab_size=len(vocab.idx_to_token),
        num_intents=len(vocab.idx_to_intent),
        num_tags=len(vocab.idx_to_tag)
    )
    base_model.load_state_dict(torch.load(model_path, map_location="cpu"))
    base_model.eval()

    onnx_model = IntentSlotONNXModel(base_model)
    onnx_model.eval()

    # Dummy inputs for tracing (batch_size=1, max_len=32)
    dummy_input_ids = torch.randint(0, len(vocab.idx_to_token), (1, 32), dtype=torch.long)
    dummy_attention_mask = torch.ones((1, 32), dtype=torch.bool)

    print(f"Exporting model to ONNX format at {ONNX_OUTPUT_PATH}...")

    torch.onnx.export(
        onnx_model,
        (dummy_input_ids, dummy_attention_mask),
        ONNX_OUTPUT_PATH,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask"],
        output_names=["intent_logits", "slot_emissions"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "intent_logits": {0: "batch_size"},
            "slot_emissions": {0: "batch_size", 1: "sequence_length"}
        },
        dynamo=False
    )

    size_mb = os.path.getsize(ONNX_OUTPUT_PATH) / (1024 * 1024)
    print(f"\n[SUCCESS] ONNX model exported successfully.")
    print(f"ONNX Model File : {ONNX_OUTPUT_PATH}")
    print(f"File Size       : {size_mb:.2f} MB")

if __name__ == "__main__":
    export_to_onnx()
