import os
import sys
import json
import torch

# Ensure code/ is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from vocab import Vocab
from preprocessing import tokenize
from model import IntentSlotModel
from json_formatter import format_output

# Path to model directory (support both 'model' and 'models')
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "model") if os.path.exists(os.path.join(ROOT_DIR, "model")) else os.path.join(ROOT_DIR, "models")

def load_inference_pipeline():
    vocab_path = os.path.join(MODELS_DIR, "vocab.json")
    model_path = os.path.join(MODELS_DIR, "model.pt")
    
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Vocab file not found at {vocab_path}.")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint file not found at {model_path}.")
        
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
    
    return model, vocab, device

def predict(text, model, vocab, device):
    tokens = tokenize(text)
    if not tokens:
        return {"intent": "None", "slots": {}}
        
    input_ids = torch.tensor([vocab.encode_tokens(tokens)], dtype=torch.long).to(device)
    attention_mask = torch.tensor([[True] * len(tokens)], dtype=torch.bool).to(device)
    
    with torch.no_grad():
        intent_logits, slot_emissions = model(input_ids, attention_mask)
        intent_idx = intent_logits.argmax(dim=-1).item()
        intent = vocab.idx_to_intent[intent_idx]
        
        decoded_tags = model.decode(slot_emissions, attention_mask)[0]
        bio_tags = [vocab.idx_to_tag[idx] for idx in decoded_tags]
        
    return format_output(tokens, intent, bio_tags)

def main():
    if len(sys.argv) < 2:
        print("Usage: python code/infer.py \"<utterance>\"")
        sys.exit(1)
        
    text = sys.argv[1]
    try:
        model, vocab, device = load_inference_pipeline()
        result = predict(text, model, vocab, device)
        print(json.dumps(result, ensure_ascii=False))
    except Exception as e:
        print(json.dumps({"error": str(e)}))

if __name__ == "__main__":
    main()
