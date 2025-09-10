import torch.nn as nn
import torch
from transformers import AutoModel

class Classifier(nn.Module):
    def __init__(self, encoder_name, freeze_model, num_classes):
        super(Classifier, self).__init__()

        self.encoder = AutoModel.from_pretrained(encoder_name, trust_remote_code=True)
        embs_size = self.encoder.config.hidden_size

        self.lstm_hidden_dim = 512
        self.dropout_prob = 0.3

        self.lstm = nn.LSTM(input_size=embs_size, hidden_size=self.lstm_hidden_dim, batch_first=True)

        self.dropout = nn.Dropout(self.dropout_prob)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(self.lstm_hidden_dim, num_classes)

        if freeze_model:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.encoder(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)

        if hasattr(outputs, 'last_hidden_state'):
            sequence_output = outputs.last_hidden_state
        else:
            raise ValueError("Expected encoder output to have 'last_hidden_state'.")

        lstm_output, _ = self.lstm(sequence_output)

        # Use mean pooling instead of hn[-1]
        final_feature = torch.mean(lstm_output, dim=1)

        final_feature = self.dropout(final_feature)
        final_feature = self.relu(final_feature)

        logits = self.classifier(final_feature)

        return logits
