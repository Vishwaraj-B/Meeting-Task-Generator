"""
Module 2: Speech-to-Text Transcription using OpenAI Whisper
Converts audio to text with word-level timestamps.
"""

import whisper
import numpy as np
import torch
import time


class WhisperTranscriber:
    """Transcribes audio using OpenAI's Whisper model."""

    def __init__(self, model_size="base", language="en"):
        """
        Initialize Whisper model.
        
        Args:
            model_size: 'tiny', 'base', 'small', 'medium', 'large'
            language: Language code (e.g., 'en')
        """
        self.model_size = model_size
        self.language = language
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Override PyTorch default device to CPU to fix transformers 'meta' tensor collision
        if hasattr(torch, 'set_default_device'):
            torch.set_default_device(self.device)

        print(f" Loading Whisper '{model_size}' model on {self.device}...")
        start = time.time()
        self.model = whisper.load_model(model_size, device=self.device)
        print(f" Whisper model loaded in {time.time()-start:.1f}s")

    def transcribe(self, audio_input, word_timestamps=True):
        """
        Transcribe audio to text.
        
        Args:
            audio_input: numpy array or path to audio file
            word_timestamps: Whether to include word-level timestamps
            
        Returns:
            dict with keys: 'text', 'segments', 'language'
        """
        print(" Transcribing audio with Whisper...")
        start = time.time()

        # Handle numpy array input
        if isinstance(audio_input, np.ndarray):
            audio_input = audio_input.astype(np.float32)

        # Build kwargs dynamically
        kwargs = {
            "word_timestamps": word_timestamps,
            "fp16": (self.device == "cuda"),
            "verbose": False,
            "initial_prompt": "Hello! Vedant and Mohak Gujarathi are here. We will discuss the project."
        }
        
        # Don't force "en" if they speak with strong non-native phonemes; let it detect or accept it
        if self.language and self.language.lower() != "auto":
             kwargs["language"] = self.language

        result = self.model.transcribe(
            audio_input,
            **kwargs
        )

        elapsed = time.time() - start
        print(f" Transcription complete in {elapsed:.1f}s")
        print(f" Detected language: {result.get('language', 'unknown')}")
        print(f" Total segments: {len(result['segments'])}")

        return {
            "full_text": result["text"].strip(),
            "segments": self._process_segments(result["segments"]),
            "language": result.get("language", "unknown"),
            "transcription_time": round(elapsed, 2)
        }

    def _process_segments(self, segments):
        """Process raw Whisper segments into a cleaner format."""
        processed = []
        for seg in segments:
            processed.append({
                "id": seg["id"],
                "start": round(seg["start"], 2),
                "end": round(seg["end"], 2),
                "text": seg["text"].strip(),
                "words": [
                    {
                        "word": w.get("word", "").strip(),
                        "start": round(w.get("start", 0), 2),
                        "end": round(w.get("end", 0), 2),
                        "probability": round(w.get("probability", 0), 3)
                    }
                    for w in seg.get("words", [])
                ]
            })
        return processed

    def transcribe_file(self, file_path, word_timestamps=True):
        """Convenience method to transcribe directly from file path."""
        return self.transcribe(file_path, word_timestamps=word_timestamps)
