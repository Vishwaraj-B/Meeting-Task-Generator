"""
Configuration for Meeting Task Generator
"""
import os

# ─── Paths ───────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(BASE_DIR, "audio_files")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Whisper Config ─────────────────────────────────────────────────
WHISPER_MODEL_SIZE = "base"          # tiny, base, small, medium, large
WHISPER_LANGUAGE = "en"

# ─── Pyannote Config ────────────────────────────────────────────────
# Get your token from https://huggingface.co/settings/tokens
# Also accept user agreements at:
#   https://huggingface.co/pyannote/speaker-diarization-3.1
#   https://huggingface.co/pyannote/segmentation-3.0
HF_AUTH_TOKEN = os.environ.get("HF_AUTH_TOKEN", "YOUR_HF_TOKEN_HERE")

# ─── Summarization Config ───────────────────────────────────────────
SUMMARIZER_MODEL = "facebook/bart-large-cnn"   # or "t5-small", "t5-base"
MAX_SUMMARY_LENGTH = 300
MIN_SUMMARY_LENGTH = 80

# ─── spaCy Config ───────────────────────────────────────────────────
SPACY_MODEL = "en_core_web_sm"       # use "en_core_web_trf" for better accuracy

# ─── Audio Recording Config ─────────────────────────────────────────
SAMPLE_RATE = 16000
CHANNELS = 1
DEFAULT_RECORD_SECONDS = 30
