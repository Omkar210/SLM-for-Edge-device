import json
import torch
from torch.utils.data import Dataset

class IntentSlotDataset(Dataset):
    def __init__(self, jsonl_path, vocab):
        self.vocab = vocab
        self.examples = []
        
        # Load examples and encode them to IDs
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                token_ids = self.vocab.encode_tokens(item["tokens"])
                intent_idx = self.vocab.encode_intent(item["intent"])
                tag_ids = self.vocab.encode_tags(item["bio_tags"])
                self.examples.append((token_ids, intent_idx, tag_ids))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

def get_collate_fn(max_len=32, pad_token_idx=0, pad_tag_idx=0):
    def collate_fn(batch):
        batch_input_ids = []
        batch_intent_ids = []
        batch_tag_ids = []
        batch_attention_mask = []
        
        for token_ids, intent_idx, tag_ids in batch:
            curr_len = len(token_ids)
            
            # Truncate if longer than max_len
            if curr_len > max_len:
                token_ids = token_ids[:max_len]
                tag_ids = tag_ids[:max_len]
                curr_len = max_len
                
            # Pad if shorter than max_len
            pad_len = max_len - curr_len
            padded_token_ids = token_ids + [pad_token_idx] * pad_len
            padded_tag_ids = tag_ids + [pad_tag_idx] * pad_len
            
            # True for non-padding tokens, False for padding tokens
            attention_mask = [True] * curr_len + [False] * pad_len
            
            batch_input_ids.append(padded_token_ids)
            batch_intent_ids.append(intent_idx)
            batch_tag_ids.append(padded_tag_ids)
            batch_attention_mask.append(attention_mask)
            
        return (
            torch.tensor(batch_input_ids, dtype=torch.long),
            torch.tensor(batch_intent_ids, dtype=torch.long),
            torch.tensor(batch_tag_ids, dtype=torch.long),
            torch.tensor(batch_attention_mask, dtype=torch.bool)
        )
    return collate_fn
