import os
import json
import re
from sklearn.model_selection import train_test_split

RAW_DIR = r"d:\CDAC\Major Project\Shee\2017-06-custom-intent-engines"
PROCESSED_DIR = r"d:\CDAC\Major Project\Shee\slm-command-understanding\data\processed"

INTENTS = [
    "PlayMusic",
    "AddToPlaylist",
    "GetWeather",
    "BookRestaurant",
    "RateBook",
    "SearchCreativeWork",
    "SearchScreeningEvent"
]

def tokenize(text):
    # Match words (including contractions like I'd, that's) or single punctuation characters
    tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", text.lower())
    return [t for t in tokens if t.strip()]

def load_raw_data():
    all_examples = []
    
    for intent in INTENTS:
        intent_dir = os.path.join(RAW_DIR, intent)
        train_file = os.path.join(intent_dir, f"train_{intent}_full.json")
        val_file = os.path.join(intent_dir, f"validate_{intent}.json")
        
        files_to_load = [train_file, val_file]
        for file_path in files_to_load:
            if not os.path.exists(file_path):
                print(f"Warning: File {file_path} does not exist.")
                continue
                
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except UnicodeDecodeError:
                with open(file_path, "r", encoding="latin-1") as f:
                    data = json.load(f)
                
            # The top-level key is the intent name
            examples = data.get(intent, [])
            for ex in examples:
                tokens = []
                bio_tags = []
                for segment in ex["data"]:
                    text = segment["text"]
                    seg_tokens = tokenize(text)
                    if not seg_tokens:
                        continue
                        
                    if "entity" in segment:
                        entity = segment["entity"]
                        for i, tok in enumerate(seg_tokens):
                            if i == 0:
                                bio_tags.append(f"B-{entity}")
                            else:
                                bio_tags.append(f"I-{entity}")
                    else:
                        bio_tags.extend(["O"] * len(seg_tokens))
                    tokens.extend(seg_tokens)
                
                # Double check alignment
                assert len(tokens) == len(bio_tags), f"Mismatch in lengths: tokens={tokens}, tags={bio_tags}"
                
                if len(tokens) > 0:
                    all_examples.append({
                        "tokens": tokens,
                        "intent": intent,
                        "bio_tags": bio_tags
                    })
                    
    print(f"Loaded {len(all_examples)} examples in total.")
    return all_examples

def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    examples = load_raw_data()
    
    # Stratified split: train 80%, dev 10%, test 10%
    intents = [ex["intent"] for ex in examples]
    
    # Split train vs dev+test (80/20)
    train_ex, temp_ex = train_test_split(
        examples, test_size=0.20, random_state=42, stratify=intents
    )
    
    # Split temp (20%) into dev (10%) and test (10%)
    temp_intents = [ex["intent"] for ex in temp_ex]
    dev_ex, test_ex = train_test_split(
        temp_ex, test_size=0.50, random_state=42, stratify=temp_intents
    )
    
    print(f"Train size: {len(train_ex)}")
    print(f"Dev size: {len(dev_ex)}")
    print(f"Test size: {len(test_ex)}")
    
    # Write to JSONL
    for name, data_list in [("train", train_ex), ("dev", dev_ex), ("test", test_ex)]:
        out_path = os.path.join(PROCESSED_DIR, f"{name}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for ex in data_list:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"Wrote {len(data_list)} examples to {out_path}")

if __name__ == "__main__":
    main()
