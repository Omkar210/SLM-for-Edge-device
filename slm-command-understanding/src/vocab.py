import json
import collections

class Vocab:
    """
    Beginner-Friendly Vocabulary Class:
    Manages simple bidirectional dictionary mappings between text tokens, 
    intent labels, and BIO slot tags to integer index numbers used by PyTorch.
    """
    def __init__(self):
        # 0 = padding token (<pad>), 1 = unknown token (<unk>)
        self.token_to_idx = {"<pad>": 0, "<unk>": 1}
        self.idx_to_token = ["<pad>", "<unk>"]
        
        self.intent_to_idx = {}
        self.idx_to_intent = []
        
        self.tag_to_idx = {}
        self.idx_to_tag = []

    def build_vocab(self, train_jsonl_path, min_freq=1):
        """Builds vocabulary maps from processed training JSONL data file."""
        token_counts = collections.Counter()
        intents = set()
        tags = set()

        with open(train_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                token_counts.update(item["tokens"])
                intents.add(item["intent"])
                tags.update(item["bio_tags"])

        # Add words meeting minimum frequency
        for token, count in token_counts.items():
            if count >= min_freq and token not in self.token_to_idx:
                self.token_to_idx[token] = len(self.idx_to_token)
                self.idx_to_token.append(token)

        # Add intent labels in alphabetical order
        for intent in sorted(intents):
            if intent not in self.intent_to_idx:
                self.intent_to_idx[intent] = len(self.idx_to_intent)
                self.idx_to_intent.append(intent)

        # Add BIO slot tags in alphabetical order
        for tag in sorted(tags):
            if tag not in self.tag_to_idx:
                self.tag_to_idx[tag] = len(self.idx_to_tag)
                self.idx_to_tag.append(tag)

    def save(self, path):
        """Saves vocabulary maps to a JSON file."""
        data = {
            "token_to_idx": self.token_to_idx,
            "idx_to_token": self.idx_to_token,
            "intent_to_idx": self.intent_to_idx,
            "idx_to_intent": self.idx_to_intent,
            "tag_to_idx": self.tag_to_idx,
            "idx_to_tag": self.idx_to_tag,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        """Loads vocabulary maps from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        v = cls()
        v.token_to_idx = data["token_to_idx"]
        v.idx_to_token = data["idx_to_token"]
        v.intent_to_idx = data["intent_to_idx"]
        v.idx_to_intent = data["idx_to_intent"]
        v.tag_to_idx = data["tag_to_idx"]
        v.idx_to_tag = data["idx_to_tag"]
        return v

    def encode_tokens(self, tokens):
        """Converts a list of word strings to integer IDs."""
        return [self.token_to_idx.get(t, 1) for t in tokens]

    def encode_tags(self, tags):
        """Converts a list of BIO tag strings to integer IDs."""
        default_idx = self.tag_to_idx.get("O", 0)
        return [self.tag_to_idx.get(t, default_idx) for t in tags]

    def encode_intent(self, intent):
        """Converts intent string to integer ID."""
        return self.intent_to_idx[intent]
