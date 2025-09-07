from transformers import Wav2Vec2Processor
import torch
from model.emotion_model import EmotionClassifier
from utils.audio_utils import load_audio

EMOTIONS = ['Happy', 'Sad', 'Angry', 'Neutral']

# Load model and processor
model = EmotionClassifier()
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")

# Load audio
audio = load_audio("dataset/AudioWAV")  # replace with your test audio

# Preprocess audio
inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)

# Predict
with torch.no_grad():
    logits = model(inputs.input_values)
    prediction = torch.argmax(logits, dim=1)

print("Predicted Emotion:", EMOTIONS[prediction])
