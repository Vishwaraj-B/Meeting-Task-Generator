#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Meeting Task Generator - Jupyter Notebook Demo

Pipeline: audio loading, Whisper transcription, speaker diarization,
text cleaning (spaCy), summarization (BART/T5), action item extraction.

Copy each "# %%" section into a separate Jupyter notebook cell.
Markdown cells start with # %% [markdown], code cells with # %%.
"""

# %% [markdown]
# # 🎙️ Meeting Task Generator
# ### Deep Learning Pipeline for Automated Meeting Analysis
# 
# **Pipeline Overview:**
# | Stage | Component | Model/Library |
# |-------|-----------|---------------|
# | 1 | Audio Input | sounddevice / AMI Corpus |
# | 2 | Transcription | OpenAI Whisper |
# | 3 | Speaker Diarization | pyannote.audio |
# | 4 | Text Cleaning | spaCy NLP |
# | 5 | Summarization | BART / T5 Transformer |
# | 6 | Action Items | spaCy NER + Zero-Shot BERT |

# %% — CELL 1: Install Dependencies
# Run this cell first to install all required packages
# !pip install torch torchaudio openai-whisper transformers datasets
# !pip install spacy soundfile librosa pyannote.audio
# !pip install streamlit pydub matplotlib tqdm
# !python -m spacy download en_core_web_sm

import sys
import os
import warnings
warnings.filterwarnings("ignore")

# Windows Terminal Emoji Fix: Override default print to safely strip emojis that crash CP1252
import builtins
original_print = builtins.print
def safe_print(*args, **kwargs):
    try:
        original_print(*args, **kwargs)
    except UnicodeEncodeError:
        safe_args = [arg.encode('cp1252', errors='ignore').decode('cp1252') if isinstance(arg, str) else arg for arg in args]
        original_print(*safe_args, **kwargs)
builtins.print = safe_print

# Add project directory to path
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.path.abspath('.')
PROJECT_DIR = os.path.dirname(script_dir)
SRC_DIR = os.path.join(PROJECT_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

print("Setup complete")
print(f"Working directory: {os.getcwd()}")

# Check GPU
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

# %% [markdown]
# ---
# ## 📦 Stage 0: Load AMI Meeting Corpus Dataset
# 
# The **AMI Meeting Corpus** contains real meeting recordings, transcripts,
# and summaries. We load it from HuggingFace.

# %% — CELL 2: Load AMI Dataset
from datasets import load_dataset
import numpy as np
import soundfile as sf
import IPython.display as ipd

print("Loading AMI Meeting Corpus from HuggingFace...")
print("   (This may take a moment on first run)")

# Load AMI dataset (streaming to avoid downloading everything)
ami_dataset = load_dataset(
    "edinburghcstr/ami",
    "ihm",                    # Individual Headset Microphone
    split="train",
    streaming=True,
    trust_remote_code=True
)

# Get a sample
sample_iterator = iter(ami_dataset)
sample = next(sample_iterator)

print(f"\nSample loaded")
print(f"   Meeting ID : {sample.get('meeting_id', 'N/A')}")
print(f"   Speaker ID : {sample.get('speaker_id', 'N/A')}")
print(f"   Text       : {sample.get('text', 'N/A')[:100]}...")

# Extract audio if available
if "audio" in sample:
    audio_array = np.array(sample["audio"]["array"], dtype=np.float32)
    audio_sr = sample["audio"]["sampling_rate"]
    print(f"   Audio SR   : {audio_sr} Hz")
    print(f"   Duration   : {len(audio_array)/audio_sr:.2f}s")

    # Save to file for pipeline use
    AUDIO_PATH = os.path.join(PROJECT_DIR, "audio_files", "ami_sample.wav")
    os.makedirs(os.path.dirname(AUDIO_PATH), exist_ok=True)
    sf.write(AUDIO_PATH, audio_array, audio_sr)
    print(f"\nAudio saved to: {AUDIO_PATH}")

    # Play audio in notebook
    print("\nPlaying audio sample:")
    ipd.display(ipd.Audio(audio_array, rate=audio_sr))
else:
    print("\nNo audio in this sample. Using text transcript instead.")
    AUDIO_PATH = None

# %% [markdown]
# ---
# ## 🎵 Stage 1: Audio Loading & Inspection
# 
# Load audio files and inspect their properties.

# %% — CELL 3: Audio Loading
from audio_handler import AudioHandler
import matplotlib.pyplot as plt

audio_handler = AudioHandler(sample_rate=16000)

# Load and inspect
if AUDIO_PATH and os.path.exists(AUDIO_PATH):
    audio_data, sr = audio_handler.load_audio(AUDIO_PATH)
    info = audio_handler.get_audio_info(audio_data, sr)

    print("\nAudio Properties:")
    for key, val in info.items():
        print(f"   {key}: {val}")

    # Visualize waveform
    fig, axes = plt.subplots(2, 1, figsize=(14, 6))

    # Waveform
    time_axis = np.arange(len(audio_data)) / sr
    axes[0].plot(time_axis, audio_data, color="#667eea", linewidth=0.5, alpha=0.8)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Audio Waveform", fontsize=14, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    # Spectrogram
    axes[1].specgram(audio_data, Fs=sr, cmap="magma", NFFT=1024)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_title("Spectrogram", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(PROJECT_DIR, "outputs", "audio_visualization.png"),
                dpi=150, bbox_inches="tight")
    plt.show()
    print("Visualization saved to outputs/audio_visualization.png")
else:
    print("No audio file available. Using text-only mode.")
    audio_data = None

# %% [markdown]
# ---
# ## 📝 Stage 2: Speech-to-Text Transcription (OpenAI Whisper)
# 
# **Whisper** is a general-purpose speech recognition model by OpenAI, 
# trained on 680,000 hours of multilingual data.
# 
# | Model | Parameters | Relative Speed | Required VRAM |
# |-------|-----------|----------------|---------------|
# | tiny | 39M | ~32x | ~1 GB |
# | base | 74M | ~16x | ~1 GB |
# | small | 244M | ~6x | ~2 GB |
# | medium | 769M | ~2x | ~5 GB |
# | large | 1550M | ~1x | ~10 GB |

# %% — CELL 4: Whisper Transcription
from transcriber import WhisperTranscriber

# Initialize Whisper (use "tiny" for fast demo, "base" or "small" for better quality)
transcriber = WhisperTranscriber(model_size="base", language="en")

# Transcribe audio OR use sample text
if AUDIO_PATH and os.path.exists(AUDIO_PATH):
    transcript = transcriber.transcribe(AUDIO_PATH)
else:
    # Fallback: use AMI text or sample meeting text
    fallback_text = sample.get("text", "") if 'sample' in dir() else ""
    if not fallback_text:
        fallback_text = """Good morning everyone. Let's start the weekly standup meeting. 
        John, can you give us an update on the backend API development?
        Sure. I've been working on the authentication module all week. 
        I will finish the OAuth integration by Friday. 
        We also need to update the database schema, and I should have that done by next Wednesday.
        Great progress. Sarah, what about the frontend dashboard?
        The dashboard redesign is almost complete. I should have the interactive prototype ready by tomorrow. 
        Can someone please review the UX mockups before Wednesday? 
        Also, we need to schedule a meeting with the client by end of this week to get their feedback.
        Alright, good. Mike, please set up the staging environment by Thursday so we can start testing.
        Don't forget we have the deadline for the quarterly report due next Monday.
        Let's also follow up with the design team about the new branding guidelines.
        Action items summary: John will complete OAuth by Friday, Sarah delivers prototype tomorrow,
        Mike sets up staging by Thursday. I will send the quarterly report draft by Sunday."""

    transcript = {
        "full_text": fallback_text.strip(),
        "segments": [{"id": i, "start": i*5.0, "end": (i+1)*5.0, "text": s.strip(), "words": []}
                     for i, s in enumerate(fallback_text.strip().split("\n")) if s.strip()],
        "language": "en",
        "transcription_time": 0.0
    }
    print("Using text transcript (no audio transcription needed)")

print(f"\nTranscription Result")
print("---")
print(f"\nFull Text ({len(transcript['full_text'].split())} words):\n")
print(transcript["full_text"][:500])
if len(transcript["full_text"]) > 500:
    print(f"\n... [{len(transcript['full_text'])} total characters]")
print(f"\nSegments: {len(transcript['segments'])}")
print(f"Language: {transcript['language']}")

# %% [markdown]
# ---
# ## 🎤 Stage 3: Speaker Diarization (pyannote.audio)
# 
# **Speaker diarization** answers the question *"who spoke when?"*
# 
# We use `pyannote/speaker-diarization-3.1` which combines:
# - Segmentation model (detect speech regions)
# - Embedding model (create speaker representations)
# - Clustering (group segments by speaker)
# 
# > ⚠️ Requires HuggingFace token. If unavailable, falls back to energy-based method.

# %% — CELL 5: Speaker Diarization
from diarizer import SpeakerDiarizer

# Initialize diarizer
# Set your HuggingFace token here (or set HF_AUTH_TOKEN env variable)
HF_TOKEN = os.environ.get("HF_AUTH_TOKEN", None)

diarizer = SpeakerDiarizer(hf_auth_token=HF_TOKEN)

if AUDIO_PATH and os.path.exists(AUDIO_PATH):
    # Run diarization
    diarization_turns = diarizer.diarize(AUDIO_PATH)

    # Assign speakers to transcript segments
    labeled_segments = diarizer.assign_speakers_to_transcript(
        transcript["segments"], diarization_turns
    )

    # Display results
    print(f"\nDiarization Results")
    print("---")

    speakers = set(t["speaker"] for t in diarization_turns)
    print(f"\nDetected {len(speakers)} speaker(s): {', '.join(sorted(speakers))}")

    # Show speaker timeline
    print(f"\n{'Speaker':<15} {'Start':>8} {'End':>8} {'Duration':>10}")
    print("-" * 45)
    for turn in diarization_turns[:15]:
        print(f"{turn['speaker']:<15} {turn['start']:>8.1f} {turn['end']:>8.1f} "
              f"{turn['duration']:>10.1f}s")

    if len(diarization_turns) > 15:
        print(f"\n... and {len(diarization_turns)-15} more turns")

    # Visualize speaker timeline
    fig, ax = plt.subplots(figsize=(14, 3))
    colors = {"SPEAKER_00": "#667eea", "SPEAKER_01": "#764ba2",
              "SPEAKER_02": "#f59e0b", "SPEAKER_03": "#22c55e"}

    for turn in diarization_turns:
        color = colors.get(turn["speaker"], "#888888")
        ax.barh(turn["speaker"], turn["duration"], left=turn["start"],
                color=color, alpha=0.8, height=0.5)

    ax.set_xlabel("Time (s)")
    ax.set_title("Speaker Timeline", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.show()
else:
    print("No audio file -- skipping diarization")
    labeled_segments = transcript["segments"]
    # Assign alternating speakers for demo
    for i, seg in enumerate(labeled_segments):
        seg["speaker"] = f"SPEAKER_0{i % 3}"

print(f"\nLabeled segments (first 5):")
for seg in labeled_segments[:5]:
    print(f"  [{seg.get('speaker', '?')}] {seg['text'][:60]}...")

# %% [markdown]
# ---
# ## 🧹 Stage 4: Text Cleaning with spaCy
# 
# **spaCy** is used to:
# - Remove filler words (um, uh, like, you know...)
# - Fix sentence boundaries
# - Extract named entities
# - Identify key noun phrases

# %% — CELL 6: Text Cleaning
from text_processor import TextProcessor

text_processor = TextProcessor(model_name="en_core_web_sm")

# Clean the transcript
cleaned = text_processor.clean_transcript(transcript["full_text"])

print(f"\nText Cleaning Results")
print("---")

# Stats
stats = cleaned["stats"]
print(f"\nCleaning Statistics:")
print(f"   Original words : {stats['original_word_count']}")
print(f"   Cleaned words  : {stats['cleaned_word_count']}")
print(f"   Words removed  : {stats['words_removed']}")
print(f"   Reduction      : {stats['reduction_percent']}%")
print(f"   Sentences      : {stats['num_sentences']}")

# Named Entities
print(f"\nNamed Entities Found ({len(cleaned['entities'])}):")
for ent in cleaned["entities"][:10]:
    print(f"   {ent['text']:<20} → {ent['label']}")

# Key Phrases
key_phrases = text_processor.extract_key_phrases(cleaned["cleaned_text"])
print(f"\nKey Phrases:")
for i, phrase in enumerate(key_phrases[:8], 1):
    print(f"   {i}. {phrase}")

# Cleaned Text
print(f"\nCleaned Transcript:")
print("---")
print(cleaned["cleaned_text"][:600])

# Visualize entity distribution
if cleaned["entities"]:
    from collections import Counter
    entity_types = Counter(e["label"] for e in cleaned["entities"])

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(entity_types.keys(), entity_types.values(),
                  color=["#667eea", "#764ba2", "#f59e0b", "#22c55e", "#ef4444",
                         "#06b6d4", "#8b5cf6", "#ec4899"][:len(entity_types)])
    ax.set_title("Named Entity Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.3, axis="y")

    for bar, count in zip(bars, entity_types.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(count), ha="center", fontweight="bold")

    plt.tight_layout()
    plt.show()

# %% [markdown]
# ---
# ## 📋 Stage 5: Meeting Summarization (BART Transformer)
# 
# We use **facebook/bart-large-cnn** — a BART model fine-tuned on CNN/DailyMail 
# summarization dataset. It generates abstractive summaries.
# 
# **BART Architecture:**
# - Encoder-Decoder transformer
# - Pre-trained with denoising autoencoder objective
# - Fine-tuned on summarization task
# - 406M parameters (BART-large)

# %% — CELL 7: Meeting Summarization
from summarizer import MeetingSummarizer

# Initialize summarizer
summarizer = MeetingSummarizer(
    model_name="facebook/bart-large-cnn",
    max_length=300,
    min_length=80
)

# Generate summary
summary_result = summarizer.summarize(cleaned["cleaned_text"])

print(f"\nMeeting Summary")
print("---")
print(f"\n{summary_result['summary']}")
print(f"\nSummary Statistics:")
print(f"   Input words     : {summary_result['input_word_count']}")
print(f"   Summary words   : {summary_result['summary_word_count']}")
print(f"   Compression     : {summary_result['compression_ratio']}x")
print(f"   Chunks processed: {summary_result['chunks_processed']}")
print(f"   Time taken      : {summary_result['time_taken']}s")

# Visualize compression
fig, ax = plt.subplots(figsize=(8, 4))
categories = ["Original Text", "Summary"]
word_counts = [summary_result["input_word_count"], summary_result["summary_word_count"]]
colors = ["#667eea", "#22c55e"]

bars = ax.barh(categories, word_counts, color=colors, height=0.5)
ax.set_xlabel("Word Count")
ax.set_title("Text Compression Ratio", fontsize=14, fontweight="bold")

for bar, count in zip(bars, word_counts):
    ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
            f"{count} words", va="center", fontweight="bold")

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## ✅ Stage 6: Action Item Extraction (spaCy NER + Zero-Shot BERT)
# 
# This stage combines:
# 1. **Regex Pattern Matching** — catches common action patterns
# 2. **Zero-Shot Classification (BART-MNLI)** — classifies sentences as action items
# 3. **spaCy NER** — extracts people, dates, organizations
# 4. **Priority Estimation** — ranks tasks by urgency keywords

# %% — CELL 8: Action Item Extraction
from action_extractor import ActionItemExtractor

# Initialize extractor
action_extractor = ActionItemExtractor(
    spacy_model="en_core_web_sm",
    use_zero_shot=True   # Set False if you don't want to download bart-large-mnli
)

# Extract action items
action_results = action_extractor.extract_action_items(
    cleaned["cleaned_text"],
    labeled_segments=labeled_segments
)

print(f"\nAction Items Extracted")
print("---")

# Display action items
for i, item in enumerate(action_results["action_items"], 1):
    print(f"\n{i}. [{item['priority']}] {item['task']}")
    print(f"   Assignee   : {item['assignee']}")
    print(f"   Speaker    : {item['speaker']}")
    print(f"   Confidence : {item['confidence']:.0%}")
    print(f"   Method     : {item['method']}")

# Deadlines
if action_results["deadlines"]:
    print(f"\nDeadlines ({len(action_results['deadlines'])} found):")
    for dl in action_results["deadlines"]:
        print(f"   {dl['deadline']}")

# Named Entities
entities = action_results["entities"]
print(f"\nRelevant Entities:")
print(f"   People       : {', '.join(entities.get('people', [])) or 'None'}")
print(f"   Dates        : {', '.join(entities.get('dates', [])) or 'None'}")
print(f"   Organizations: {', '.join(entities.get('organizations', [])) or 'None'}")

# Visualize action items by priority
from collections import Counter
priorities = Counter(item["priority"] for item in action_results["action_items"])

if priorities:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Priority distribution
    colors_map = {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "NORMAL": "#22c55e"}
    p_colors = [colors_map.get(k, "#888") for k in priorities.keys()]
    ax1.pie(priorities.values(), labels=priorities.keys(), colors=p_colors,
            autopct="%1.0f%%", startangle=90, textprops={"fontweight": "bold"})
    ax1.set_title("Priority Distribution", fontsize=13, fontweight="bold")

    # Confidence distribution
    confidences = [item["confidence"] for item in action_results["action_items"]]
    ax2.hist(confidences, bins=10, color="#667eea", alpha=0.8, edgecolor="white")
    ax2.set_xlabel("Confidence Score")
    ax2.set_ylabel("Count")
    ax2.set_title("Confidence Distribution", fontsize=13, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.show()

# %% [markdown]
# ---
# ## 📊 Final Results Dashboard

# %% — CELL 9: Final Results Dashboard
import pandas as pd

print("Final Results Dashboard")
print("---")

# Meeting Summary
print(f"\nMeeting Summary")
print("---")
print(summary_result["summary"])

# Action Items Table
print(f"\nAction Items Table")
print("---")

if action_results["action_items"]:
    df_actions = pd.DataFrame([
        {
            "#": i+1,
            "Priority": item["priority"],
            "Task": item["task"][:60] + ("..." if len(item["task"]) > 60 else ""),
            "Assignee": item["assignee"],
            "Confidence": f"{item['confidence']:.0%}"
        }
        for i, item in enumerate(action_results["action_items"])
    ])
    print(df_actions.to_string(index=False))

# Pipeline Summary
print(f"\nPipeline Summary")
print("---")

pipeline_summary = {
    "Stage": [
        "1. Audio Loading",
        "2. Whisper Transcription",
        "3. Speaker Diarization",
        "4. spaCy Text Cleaning",
        "5. BART Summarization",
        "6. Action Extraction"
    ],
    "Status": ["Done"] * 6,
    "Details": [
        f"{info['duration_seconds'] if 'info' in dir() else 'N/A'}s audio" if audio_data is not None else "Text mode",
        f"{len(transcript['segments'])} segments, {transcript['language']}",
        f"{len(set(s.get('speaker','?') for s in labeled_segments))} speakers",
        f"{stats['original_word_count']}→{stats['cleaned_word_count']} words ({stats['reduction_percent']}% reduction)",
        f"{summary_result['compression_ratio']}x compression in {summary_result['time_taken']}s",
        f"{len(action_results['action_items'])} items, {len(action_results['deadlines'])} deadlines"
    ]
}

df_pipeline = pd.DataFrame(pipeline_summary)
print(df_pipeline.to_string(index=False))

# Save all results
import json
from datetime import datetime

final_results = {
    "timestamp": datetime.now().isoformat(),
    "summary": summary_result["summary"],
    "action_items": action_results["action_items"],
    "deadlines": action_results["deadlines"],
    "entities": action_results["entities"],
    "key_phrases": key_phrases,
    "cleaning_stats": stats,
    "full_cleaned_transcript": cleaned["cleaned_text"]
}

output_path = os.path.join(PROJECT_DIR, "outputs", "final_results.json")
os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, "w") as f:
    json.dump(final_results, f, indent=2, ensure_ascii=False)

print(f"\nAll results saved to: {output_path}")
print("\nPipeline complete.")

# %% [markdown]
# ---
# ## 🌐 Launch Streamlit Web App
# 
# To launch the interactive web interface, run in terminal:
# ```bash
# streamlit run app.py
# ```
# 
# Or uncomment and run the cell below:

# %% — CELL 10: Launch Streamlit (Optional)
# Uncomment the line below to launch Streamlit from the notebook
# !streamlit run app.py
