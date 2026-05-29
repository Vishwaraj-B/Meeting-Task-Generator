"""
Module 1: Audio Recording & Loading
Handles microphone recording and loading audio files.
"""

import numpy as np
import soundfile as sf
import os

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except Exception:
    SOUNDDEVICE_AVAILABLE = False
    print("[WARN] sounddevice not available — recording disabled, file loading still works.")


class AudioHandler:
    """Handles audio recording from microphone and loading from files."""

    def __init__(self, sample_rate=16000, channels=1):
        self.sample_rate = sample_rate
        self.channels = channels

    def record_audio(self, duration_seconds=30, save_path=None):
        """
        Record audio from microphone.
        
        Args:
            duration_seconds: How long to record (seconds)
            save_path: Optional path to save the .wav file
            
        Returns:
            tuple: (audio_numpy_array, sample_rate)
        """
        if not SOUNDDEVICE_AVAILABLE:
            raise RuntimeError("sounddevice is not available. Use load_audio() instead.")

        print(f"  Recording for {duration_seconds} seconds... Speak now!")
        audio_data = sd.rec(
            int(duration_seconds * self.sample_rate),
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype='float32'
        )
        sd.wait()  # Wait until recording is finished
        print(" Recording complete!")

        # Flatten to 1D if mono
        audio_data = audio_data.flatten()

        if save_path:
            sf.write(save_path, audio_data, self.sample_rate)
            print(f"💾 Audio saved to: {save_path}")

        return audio_data, self.sample_rate

    def load_audio(self, file_path):
        """
        Load audio from a file (.wav, .mp3, .flac, etc.)
        
        Args:
            file_path: Path to audio file
            
        Returns:
            tuple: (audio_numpy_array, sample_rate)
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        try:
            # Fast load for wav/flac
            audio_data, sr = sf.read(file_path, dtype='float32')
        except Exception:
            # Fallback for m4a/mp3 using librosa (requires ffmpeg)
            try:
                import librosa
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    audio_data, sr = librosa.load(file_path, sr=None)
            except Exception as e:
                import traceback
                error_trace = traceback.format_exc()
                if "NoBackendError" in error_trace or "LibsndfileError" in error_trace:
                    raise RuntimeError(
                        "FFmpeg is missing from your Windows system. "
                        "Python cannot natively decode .m4a or .mp3 files without it. "
                        "Permanent Fix: Convert your audio to a standard '.wav' file and use that instead!"
                    )
                raise e

        # Convert stereo to mono if needed
        if len(audio_data.shape) > 1 and audio_data.ndim >= 2:
            # sf yields (frames, channels), librosa yields (channels, frames)
            if audio_data.shape[1] == 2:
                audio_data = np.mean(audio_data, axis=1) # sf format
            else:
                audio_data = np.mean(audio_data, axis=0) # librosa format

        # Resample if needed
        if sr != self.sample_rate:
            import librosa
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate
            print(f" Resampled audio to {self.sample_rate} Hz")

        print(f" Loaded audio: {os.path.basename(file_path)} ({len(audio_data)/sr:.1f}s, {sr}Hz)")

        return audio_data, sr

    def get_audio_info(self, audio_data, sample_rate):
        """Return basic info about audio data."""
        duration = len(audio_data) / sample_rate
        return {
            "duration_seconds": round(duration, 2),
            "sample_rate": sample_rate,
            "num_samples": len(audio_data),
            "dtype": str(audio_data.dtype),
            "max_amplitude": round(float(np.max(np.abs(audio_data))), 4)
        }
