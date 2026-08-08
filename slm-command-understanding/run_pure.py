import os
import sys
import json
import re
import math
import time

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, x))))

def tanh(x):
    return math.tanh(max(-500.0, min(500.0, x)))

def matmul_vec(matrix, vector):
    out = []
    for row in matrix:
        val = 0.0
        for a, b in zip(row, vector):
            val += a * b
        out.append(val)
    return out

def vec_add(v1, v2):
    return [a + b for a, b in zip(v1, v2)]

def argmax(lst):
    best_i, best_v = 0, lst[0]
    for i in range(1, len(lst)):
        if lst[i] > best_v:
            best_v = lst[i]
            best_i = i
    return best_i

def tokenize(text):
    text = text.strip().strip('"').strip("'")
    tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", text.lower())
    return [t for t in tokens if t.strip()]

def format_output(tokens, intent, bio_tags):
    raw_slots = {}
    curr_name = None
    curr_tokens = []
    
    for token, tag in zip(tokens, bio_tags):
        if tag == "O":
            if curr_name:
                raw_slots[curr_name] = " ".join(curr_tokens)
                curr_name, curr_tokens = None, []
        elif tag.startswith("B-"):
            if curr_name:
                raw_slots[curr_name] = " ".join(curr_tokens)
            curr_name = tag[2:]
            curr_tokens = [token]
        elif tag.startswith("I-"):
            if curr_name == tag[2:]:
                curr_tokens.append(token)
            else:
                if curr_name:
                    raw_slots[curr_name] = " ".join(curr_tokens)
                curr_name = tag[2:]
                curr_tokens = [token]
    if curr_name:
        raw_slots[curr_name] = " ".join(curr_tokens)
        
    return {"intent": intent, "slots": raw_slots}

class PurePythonBiGRU:
    def __init__(self, weights, hidden_dim=128):
        self.H = hidden_dim
        self.w_ih0 = weights["gru.weight_ih_l0"]
        self.w_hh0 = weights["gru.weight_hh_l0"]
        self.b_ih0 = weights["gru.bias_ih_l0"]
        self.b_hh0 = weights["gru.bias_hh_l0"]

        self.w_ih0_r = weights["gru.weight_ih_l0_reverse"]
        self.w_hh0_r = weights["gru.weight_hh_l0_reverse"]
        self.b_ih0_r = weights["gru.bias_ih_l0_reverse"]
        self.b_hh0_r = weights["gru.bias_hh_l0_reverse"]

        self.w_ih1 = weights["gru.weight_ih_l1"]
        self.w_hh1 = weights["gru.weight_hh_l1"]
        self.b_ih1 = weights["gru.bias_ih_l1"]
        self.b_hh1 = weights["gru.bias_hh_l1"]

        self.w_ih1_r = weights["gru.weight_ih_l1_reverse"]
        self.w_hh1_r = weights["gru.weight_hh_l1_reverse"]
        self.b_ih1_r = weights["gru.bias_ih_l1_reverse"]
        self.b_hh1_r = weights["gru.bias_hh_l1_reverse"]

    def _gru_cell(self, x, h, w_ih, w_hh, b_ih, b_hh):
        H = self.H
        ih = vec_add(matmul_vec(w_ih, x), b_ih)
        hh = vec_add(matmul_vec(w_hh, h), b_hh)

        r = [sigmoid(ih[i] + hh[i]) for i in range(H)]
        z = [sigmoid(ih[H + i] + hh[H + i]) for i in range(H)]
        n = [tanh(ih[2*H + i] + r[i] * hh[2*H + i]) for i in range(H)]
        h_new = [(1.0 - z[i]) * n[i] + z[i] * h[i] for i in range(H)]
        return h_new

    def forward(self, embeddings):
        seq_len = len(embeddings)
        H = self.H

        # Layer 0 Forward
        h_fwd_0 = [[0.0] * H for _ in range(seq_len + 1)]
        for t in range(seq_len):
            h_fwd_0[t+1] = self._gru_cell(embeddings[t], h_fwd_0[t], self.w_ih0, self.w_hh0, self.b_ih0, self.b_hh0)

        # Layer 0 Reverse
        h_rev_0 = [[0.0] * H for _ in range(seq_len + 1)]
        for t in range(seq_len - 1, -1, -1):
            h_rev_0[t] = self._gru_cell(embeddings[t], h_rev_0[t+1], self.w_ih0_r, self.w_hh0_r, self.b_ih0_r, self.b_hh0_r)

        out_l0 = [h_fwd_0[t+1] + h_rev_0[t] for t in range(seq_len)]

        # Layer 1 Forward
        h_fwd_1 = [[0.0] * H for _ in range(seq_len + 1)]
        for t in range(seq_len):
            h_fwd_1[t+1] = self._gru_cell(out_l0[t], h_fwd_1[t], self.w_ih1, self.w_hh1, self.b_ih1, self.b_hh1)

        # Layer 1 Reverse
        h_rev_1 = [[0.0] * H for _ in range(seq_len + 1)]
        for t in range(seq_len - 1, -1, -1):
            h_rev_1[t] = self._gru_cell(out_l0[t], h_rev_1[t+1], self.w_ih1_r, self.w_hh1_r, self.b_ih1_r, self.b_hh1_r)

        out_l1 = [h_fwd_1[t+1] + h_rev_1[t] for t in range(seq_len)]
        intent_repr = h_fwd_1[seq_len] + h_rev_1[0]

        return out_l1, intent_repr

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(script_dir, "model_weights.json")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(script_dir, "models", "model_weights.json")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(script_dir, "model", "model_weights.json")

    if not os.path.exists(weights_path):
        print(f"Error: model_weights.json not found in {script_dir}")
        sys.exit(1)

    print("Loading Pure Python Model Weights (no PyTorch required)...")
    start_load = time.time()
    with open(weights_path, "r", encoding="utf-8") as f:
        weights = json.load(f)
    print(f"Model loaded in {time.time() - start_load:.2f}s!")

    token_to_idx = weights["vocab_token_to_idx"]
    idx_to_intent = weights["vocab_idx_to_intent"]
    idx_to_tag = weights["vocab_idx_to_tag"]
    emb_table = weights["embedding.weight"]
    w_intent = weights["intent_classifier.weight"]
    b_intent = weights["intent_classifier.bias"]
    w_slot = weights["slot_classifier.weight"]
    b_slot = weights["slot_classifier.bias"]

    bigru = PurePythonBiGRU(weights)

    query = sys.argv[1] if len(sys.argv) > 1 else "play a song by adele"
    tokens = tokenize(query)
    token_ids = [token_to_idx.get(t, 1) for t in tokens]

    start_t = time.time()
    # 1. Embedding lookup
    embeddings = [emb_table[idx] for idx in token_ids]

    # 2. BiGRU Forward
    seq_repr, intent_repr = bigru.forward(embeddings)

    # 3. Intent Classification Head
    intent_logits = vec_add(matmul_vec(w_intent, intent_repr), b_intent)
    intent_idx = argmax(intent_logits)
    intent = idx_to_intent[intent_idx]

    # 4. Slot Classification Head per token
    bio_tags = []
    for step_vector in seq_repr:
        slot_logits = vec_add(matmul_vec(w_slot, step_vector), b_slot)
        tag_idx = argmax(slot_logits)
        bio_tags.append(idx_to_tag[tag_idx])

    latency_ms = (time.time() - start_t) * 1000.0

    result = format_output(tokens, intent, bio_tags)

    print("\n" + "=" * 55)
    print("      PURE PYTHON SLM INFERENCE RESULT (Zero Dependencies)")
    print("=" * 55)
    print(f"Query    : {query}")
    print(f"Latency  : {latency_ms:.2f} ms")
    print("Parsed JSON:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("=" * 55)

if __name__ == "__main__":
    main()
