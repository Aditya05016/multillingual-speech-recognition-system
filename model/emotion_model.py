from transformers import Wav2Vec2Model, Wav2Vec2Processor
import torch.nn as nn

class EmotionClassifier(nn.Module):
    def __init__(self):
        super(EmotionClassifier, self).__init__()
        self.wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.fc = nn.Linear(self.wav2vec.config.hidden_size, 4)  # 4 emotions for demo

    def forward(self, input_values):
        outputs = self.wav2vec(input_values).last_hidden_state
        mean_output = outputs.mean(dim=1)
        return self.fc(mean_output)
