# Mood-Aware Generative AI Music Platform
# Core Analysis and Generation Pipeline

import os
import librosa
import numpy as np
import pandas as pd
import scipy.io.wavfile
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

def load_and_generate_music(prompt_text, output_filename="generated_music.wav"):
    """Load MusicGen model and generate music from a prompt"""
    print(f"Loading model and generating music for prompt: '{prompt_text}'...")
    model_name = "facebook/musicgen-small"
    processor = AutoProcessor.from_pretrained(model_name)
    model = MusicgenForConditionalGeneration.from_pretrained(model_name).to("cuda")
    
    inputs = processor(text=[prompt_text], padding=True, return_tensors="pt").to("cuda")
    audio_values = model.generate(**inputs, max_new_tokens=256)
    
    sampling_rate = model.config.audio_encoder.sampling_rate
    audio_data = audio_values[0].cpu().numpy()
    
    scipy.io.wavfile.write(output_filename, rate=sampling_rate, data=audio_data.T)
    print(f"Saved generated music to {output_filename}")

def extract_audio_features(file_path):
    """Extract 75 key audio features using librosa (MFCC, Chroma, Spectral, etc.)"""
    try:
        y, sr = librosa.load(file_path, sr=22050, mono=True, duration=30)
        features = {}
        
        # MFCC extraction
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        for i in range(20):
            features[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
            features[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))
            
        # Chroma extraction
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        for i in range(12):
            features[f"chroma_{i+1}_mean"] = float(np.mean(chroma[i]))
            features[f"chroma_{i+1}_std"] = float(np.std(chroma[i]))
            
        # Spectral & Temporal Features
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        features["spectral_centroid_mean"] = float(np.mean(centroid))
        features["spectral_centroid_std"] = float(np.std(centroid))
        
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        features["spectral_bandwidth_mean"] = float(np.mean(bandwidth))
        features["spectral_bandwidth_std"] = float(np.std(bandwidth))
        
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        features["spectral_rolloff_mean"] = float(np.mean(rolloff))
        features["spectral_rolloff_std"] = float(np.std(rolloff))
        
        zcr = librosa.feature.zero_crossing_rate(y)
        features["zero_crossing_mean"] = float(np.mean(zcr))
        features["zero_crossing_std"] = float(np.std(zcr))
        
        rms = librosa.feature.rms(y=y)
        features["rms_mean"] = float(np.mean(rms))
        features["rms_std"] = float(np.std(rms))
        
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features["tempo"] = float(np.asarray(tempo).flatten()[0])
        
        return features
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

if __name__ == '__main__':
    print("Mood-Aware Platform initialized successfully!")
""" 
