import librosa
import matplotlib.pyplot as plt
def load_audio(path, sr=16000):
    audio, _ = librosa.load(path, sr=sr)
    return audio

# 🟢 Test with ONE audio file from your dataset
audio_path = 'dataset/AudioWAV/1001_DFA_ANG_XX.wav'  # Make sure this file exists
audio_tensor = load_audio(audio_path)

print(f"Audio loaded successfully. Shape: {audio_tensor.shape}")

plt.figure(figsize=(10, 4))
plt.plot(audio_tensor)
plt.title("Audio Waveform")
plt.xlabel("Time (samples)")
plt.ylabel("Amplitude")
plt.show()

def extract_mfcc(audio, sr=16000, n_mfcc=13):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return mfcc

# Define the plot_audio_waveform function
def plot_audio_waveform(audio, sr=16000):
    plt.figure(figsize=(10, 4))
    plt.plot(audio)
    plt.title("Audio Waveform")
    plt.xlabel("Time (samples)")
    plt.ylabel("Amplitude")
    plt.show()

# Test with ONE audio file from your dataset
audio_path = 'dataset/AudioWAV/1001_DFA_DIS_XX.wav'  # Make sure this file exists
audio_tensor = load_audio(audio_path)

# Plot the waveform
plot_audio_waveform(audio_tensor, sr=16000)

# Extract MFCC features
mfcc_features = extract_mfcc(audio_tensor)
print(f"MFCC Features Shape: {mfcc_features.shape}")
