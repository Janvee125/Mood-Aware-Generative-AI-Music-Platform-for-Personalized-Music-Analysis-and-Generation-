# Mood-Aware Generative AI Music Platform

This repository contains the complete pipeline for a Mood-Aware Generative AI Music Platform, focusing on personalized music analysis, emotion-based classification, and AI-driven music generation.

## Features
- **Feature Extraction**: Extract 75 robust features (MFCCs, Chroma Energy, Spectral Rolloff/Centroid, Zero Crossing Rate, RMS, Tempo) using `librosa`.
- **Emotion Mapping**: Label and categorize audio tracks into dynamic emotional quadrants (Happy, Sad, Calm, Angry) based on Valence and Arousal thresholds.
- **Music Generation**: Leverage Transformer-based conditional text-to-audio generation models (`MusicGen-small`) to compose unique audio files matching specialized mood prompts.
- **Automation**: Fully configurable Python pipeline ready for training machine learning estimators.
