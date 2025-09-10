import torch.nn as nn
from transformers import AutoModel

class Classifier(nn.Module):
    def __init__(self, encoder_name, freeze_model, num_classes):
        super(Classifier, self).__init__()

        self.encoder = AutoModel.from_pretrained(encoder_name, trust_remote_code=True)
        embs_size = self.encoder.config.hidden_size

        cnn_out_channels=128
        kernel_size=3
        dropout_prob=0.3
        
        # CNN layer
        self.conv = nn.Conv1d(in_channels=embs_size, 
                              out_channels=cnn_out_channels, 
                              kernel_size=kernel_size, 
                              padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)

        # Dropout and final linear classifier
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(cnn_out_channels, num_classes)

        if freeze_model:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):

        outputs = self.encoder(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)

        if hasattr(outputs, 'last_hidden_state'):
            sequence_output = outputs.last_hidden_state  # (batch, seq_len, hidden)
        else:
            raise ValueError("Expected encoder output to have 'last_hidden_state'.")

        # Convert to (batch, hidden, seq_len) for Conv1d
        x = sequence_output.permute(0, 2, 1)

        # Apply CNN + ReLU + Pooling
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x).squeeze(-1)  # (batch, channels)

        # Dropout and classification
        x = self.dropout(x)
        logits = self.classifier(x)

        return logits
