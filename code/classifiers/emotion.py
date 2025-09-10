import torch.nn as nn
from transformers import AutoModel

class Classifier(nn.Module):
    def __init__(self, encoder_name, freeze_model, num_classes):
        super(Classifier, self).__init__()
        
        self.encoder_name = encoder_name

        self.encoder = AutoModel.from_pretrained(encoder_name, trust_remote_code=True)

        embs_size = self.encoder.config.hidden_size

        if embs_size == 768:
            reduced_embs_size = 256
        elif embs_size == 1024:
            reduced_embs_size = 512
        else:
            raise ValueError("You need to specify 'reduced_embs_size' for that 'embs_size'.")

        # linear classifier
        self.classifier = nn.Sequential(
            nn.Linear(embs_size, reduced_embs_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(reduced_embs_size, num_classes)
        )

        if freeze_model:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):

        outputs = self.encoder(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)

        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            pooled_output = outputs.pooler_output
        elif hasattr(outputs, 'last_hidden_state'):
            pooled_output = outputs.last_hidden_state[:, 0, :]  # CLS token is typically at index 0
        else:
            pooled_output = outputs
        
        logits = self.classifier(pooled_output)

        return logits