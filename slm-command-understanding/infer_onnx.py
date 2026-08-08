import os
import sys
import json
import time
import numpy as np
import onnxruntime as ort

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.append(SRC_DIR)

from vocab import Vocab
from preprocessing import tokenize
from json_formatter import format_output

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
ONNX_PATH = os.path.join(MODELS_DIR, "model.onnx")
VOCAB_PATH = os.path.join(MODELS_DIR, "vocab.json")

def load_onnx_pipeline():
    if not os.path.exists(ONNX_PATH) or not os.path.exists(VOCAB_PATH):
        raise FileNotFoundError(f"Missing {ONNX_PATH} or {VOCAB_PATH}.")
        
    vocab = Vocab.load(VOCAB_PATH)
    session = ort.InferenceSession(ONNX_PATH)
    return session, vocab

def predict_onnx(text, session, vocab):
    tokens = tokenize(text)
    if not tokens:
        return {"intent": "None", "slots": {}}
        
    encoded_ids = vocab.encode_tokens(tokens)
    input_ids = np.array([encoded_ids], dtype=np.int64)
    
    ort_inputs = {
        "input_ids": input_ids
    }
    
    start_t = time.time()
    intent_logits, slot_emissions = session.run(None, ort_inputs)
    latency_ms = (time.time() - start_t) * 1000.0
    
    intent_idx = int(np.argmax(intent_logits[0]))
    intent = vocab.idx_to_intent[intent_idx]
    
    slot_preds = np.argmax(slot_emissions[0], axis=-1)
    bio_tags = [vocab.idx_to_tag[idx] for idx in slot_preds]
    
    result = format_output(tokens, intent, bio_tags)
    return result, latency_ms

def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "play a song by adele"
    session, vocab = load_onnx_pipeline()
    result, lat = predict_onnx(query, session, vocab)
    print(f"\n[ONNX Runtime Mobile Engine Output]")
    print(f"Query    : {query}")
    print(f"Latency  : {lat:.2f} ms")
    print("Parsed JSON:")
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
