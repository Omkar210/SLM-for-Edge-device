import torch
import torch.nn as nn
from torchcrf import CRF

class IntentSlotModel(nn.Module):
    """
    Beginner-Friendly Joint Intent Classification + Slot Filling PyTorch Model.
    
    Model Architecture (Step-by-Step):
    1. Embedding Layer  : Maps word IDs to 128-dim dense vectors.
    2. BiGRU Encoder    : 2-layer Bidirectional GRU to capture sentence context.
    3. Intent Head      : Linear classifier predicting 1 of 7 intent categories.
    4. Slot Head        : Linear layer predicting 1 of 72 BIO tag emission scores.
    5. CRF Tagging Head : Conditional Random Field with Viterbi decoding for sequence slots.
    """
    def __init__(self, vocab_size, num_intents, num_tags, 
                 embedding_dim=128, hidden_dim=128, num_layers=2, dropout=0.5):
        super().__init__()
        
        # 1. Word Embedding Layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # 2. Bidirectional GRU Encoder
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Output vector size from BiGRU is 2 * hidden_dim (128 forward + 128 backward = 256)
        gru_output_dim = 2 * hidden_dim
        
        # 3. Intent Classification Head (sentence-level)
        self.intent_classifier = nn.Linear(gru_output_dim, num_intents)
        
        # 4. Slot Tagging Emission Head (token-level)
        self.slot_classifier = nn.Linear(gru_output_dim, num_tags)
        
        # 5. CRF Layer for slot tag sequence modeling
        self.crf = CRF(num_tags, batch_first=True)

    def forward(self, input_ids, attention_mask):
        """
        Forward pass of the model.
        Returns tuple: (intent_logits, slot_emissions)
        """
        # Look up word embeddings
        embedded = self.dropout(self.embedding(input_ids))
        
        # Pass embeddings through 2-layer BiGRU
        gru_out, hidden_state = self.gru(embedded)
        gru_out = self.dropout(gru_out)
        
        # Concatenate final forward and backward hidden states for Intent Prediction
        # hidden_state[-2] is last forward layer, hidden_state[-1] is last backward layer
        intent_repr = torch.cat([hidden_state[-2], hidden_state[-1]], dim=-1)
        intent_logits = self.intent_classifier(intent_repr)
        
        # Project token representations into BIO Tag Emission scores
        slot_emissions = self.slot_classifier(gru_out)
        
        return intent_logits, slot_emissions

    def loss(self, input_ids, attention_mask, intent_labels, tag_ids, lambda_slot=1.0):
        """
        Calculates Joint Loss:
        Total Loss = Intent Cross-Entropy Loss + Slot CRF NLL Loss
        """
        intent_logits, slot_emissions = self.forward(input_ids, attention_mask)
        
        # Intent classification loss
        intent_loss = nn.CrossEntropyLoss()(intent_logits, intent_labels)
        
        # Slot filling CRF negative log likelihood loss
        slot_loss = -self.crf(slot_emissions, tag_ids, mask=attention_mask, reduction="mean")
        
        total_loss = intent_loss + lambda_slot * slot_loss
        return total_loss, intent_loss, slot_loss

    def decode(self, slot_emissions, attention_mask):
        """Decodes slot emission scores into best tag sequence using Viterbi decoding."""
        return self.crf.decode(slot_emissions, mask=attention_mask)
