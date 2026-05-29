# 🎙️ Meeting Task Generator

A **Deep Learning Pipeline** that automatically transcribes meeting audio, identifies speakers, cleans transcripts, generates summaries, and extracts action items.

##  Architecture

```
Audio Input ──→ Whisper STT ──→ pyannote Diarization ──→ spaCy Cleaning ──→ BART Summary ──→ Action Items
     │              │                   │                      │                │               │
  .wav/.mp3     Transcription      "Who spoke when"      Remove fillers    Abstractive     Tasks, Deadlines
  or Record     with timestamps     Speaker labels       Fix sentences      Summary        Assignees
```

##  Pipeline Stages

| Stage | Component | Model / Library | Purpose |
|-------|-----------|-----------------|---------|
| 1 | Audio Handler | `sounddevice`, `soundfile` | Record or load audio files |
| 2 | Transcription | **OpenAI Whisper** (`base`) | Speech-to-text with timestamps |
| 3 | Diarization | **pyannote.audio** 3.1 | Speaker identification |
| 4 | Text Cleaning | **spaCy** (`en_core_web_sm`) | Remove fillers, fix grammar, NER |
| 5 | Summarization | **BART-large-CNN** / T5 | Abstractive meeting summary |
| 6 | Action Items | **spaCy NER + BART-MNLI** | Extract tasks, deadlines, assignees |

##  Project Structure

```
dl project/
├── audio_handler.py      # Stage 1: Audio recording & loading
├── transcriber.py        # Stage 2: Whisper speech-to-text
├── diarizer.py           # Stage 3: pyannote speaker diarization
├── text_processor.py     # Stage 4: spaCy text cleaning
├── summarizer.py         # Stage 5: BART/T5 summarization
├── action_extractor.py   # Stage 6: Action item extraction
├── meeting_pipeline.py   # Full pipeline orchestrator
├── config.py             # Configuration settings
├── app.py                # Streamlit web application
├── notebook_demo.py      # Jupyter notebook demo (copy cells)
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── audio_files/          # Audio input directory
└── outputs/              # Pipeline output results
```

##  Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Run in Jupyter Notebook

Open `notebook_demo.py` and copy each `# %%` section into a separate Jupyter notebook cell. The file is organized with clear cell markers:

- **Cell 1**: Install & setup
- **Cell 2**: Load AMI Meeting Corpus
- **Cell 3**: Audio loading & visualization
- **Cell 4**: Whisper transcription
- **Cell 5**: Speaker diarization
- **Cell 6**: spaCy text cleaning
- **Cell 7**: BART summarization
- **Cell 8**: Action item extraction
- **Cell 9**: Final results dashboard

### 3. Run Streamlit Web App

```bash
streamlit run app.py
```

### 4. Run Full Pipeline (Python)

```python
from meeting_pipeline import MeetingPipeline

pipeline = MeetingPipeline(
    whisper_model="base",
    summarizer_model="facebook/bart-large-cnn",
    use_diarization=False,
    use_zero_shot=True
)

# From audio file
results = pipeline.process_audio_file("audio_files/meeting.wav")

# From text transcript
results = pipeline.process_text("Your meeting transcript here...")

# Display results
MeetingPipeline.print_results(results)
```

##  Dataset: AMI Meeting Corpus

The [AMI Meeting Corpus](https://huggingface.co/datasets/edinburghcstr/ami) contains:
- **100+ hours** of real meeting recordings
- Individual headset microphone (IHM) audio
- Manual transcriptions and summaries
- Speaker annotations

```python
from datasets import load_dataset
ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True, trust_remote_code=True)
sample = next(iter(ami))
```

##  Notes

- **GPU recommended** for Whisper medium/large models and BART summarization
- **HuggingFace token required** for pyannote.audio diarization — get one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
- If pyannote is unavailable, the system falls back to energy-based speaker detection
- First run downloads ~2-3 GB of model weights
