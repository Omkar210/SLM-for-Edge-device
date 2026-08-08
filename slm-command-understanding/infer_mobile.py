import os
import sys
import json
import time
import torch

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.append(SRC_DIR)

from vocab import Vocab
from preprocessing import tokenize
from json_formatter import format_output

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
MOBILE_PTL_PATH = os.path.join(MODELS_DIR, "slm_mobile.ptl")
VOCAB_PATH = os.path.join(MODELS_DIR, "vocab.json")

def load_mobile_pipeline():
    if not os.path.exists(MOBILE_PTL_PATH) or not os.path.exists(VOCAB_PATH):
        raise FileNotFoundError(f"Missing {MOBILE_PTL_PATH} or {VOCAB_PATH}.")
        
    vocab = Vocab.load(VOCAB_PATH)
    mobile_model = torch.jit.load(MOBILE_PTL_PATH)
    mobile_model.eval()
    return mobile_model, vocab

def predict_mobile(text, mobile_model, vocab):
    tokens = tokenize(text)
    if not tokens:
        return {"intent": "None", "slots": {}}
        
    encoded_ids = vocab.encode_tokens(tokens)
    input_ids = torch.tensor([encoded_ids], dtype=torch.long)
    
    start_t = time.time()
    with torch.no_grad():
        intent_logits, slot_emissions = mobile_model(input_ids)
    latency_ms = (time.time() - start_t) * 1000.0
    
    intent_idx = intent_logits.argmax(dim=-1).item()
    intent = vocab.idx_to_intent[intent_idx]
    
    slot_preds = slot_emissions[0].argmax(dim=-1).tolist()
    bio_tags = [vocab.idx_to_tag[idx] for idx in slot_preds]
    
    result = format_output(tokens, intent, bio_tags)
    return result, latency_ms

def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "play a song by adele"
    mobile_model, vocab = load_mobile_pipeline()
    result, lat = predict_mobile(query, mobile_model, vocab)
    print(f"\n[PyTorch Mobile Engine Output]")
    print(f"Query    : {query}")
    print(f"Latency  : {lat:.2f} ms")
    print("Parsed JSON:")
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
