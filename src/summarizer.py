"""
Module 5: Meeting Summarization using BART / T5 Transformers
Generates concise meeting summaries from cleaned transcripts.
"""

import torch
import time
import textwrap


class MeetingSummarizer:
    """Generates meeting summaries using BART or T5 transformer models."""

    def __init__(self, model_name="facebook/bart-large-cnn",
                 max_length=300, min_length=80):
        """
        Initialize the summarization model.
        
        Args:
            model_name: HuggingFace model name
            max_length: Maximum summary length in tokens
            min_length: Minimum summary length in tokens
        """
        self.model_name = model_name
        self.max_length = max_length
        self.min_length = min_length
        self.device = 0 if torch.cuda.is_available() else -1

        try:
            from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
        except ImportError as e:
            print(f"Transformers import error: {e}")

        print(f" Loading summarization model '{model_name}'...")
        start = time.time()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # SPEED OPTIMIZATION: Load in half-precision (FP16) on GPU to double speed
        model_kwargs = {}
        if self.device == 0 or str(self.device) == 'cuda':
            model_kwargs["torch_dtype"] = torch.float16
            
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **model_kwargs)

        self.summarizer = pipeline(
            "summarization",
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device
        )

        # Get max input length for model
        self.max_input_length = self.tokenizer.model_max_length
        if self.max_input_length > 100000:
            self.max_input_length = 1024  # fallback for models without explicit max

        print(f" Summarizer loaded in {time.time()-start:.1f}s")
        print(f"  Max input tokens: {self.max_input_length}")

    def summarize(self, text):
        """
        Generate a summary of the meeting transcript.
        
        Args:
            text: Cleaned meeting transcript text
            
        Returns:
            dict with 'summary', 'chunks_processed', 'input_length'
        """
        print(" Generating meeting summary...")
        start = time.time()

        # Handle long texts by chunking
        chunks = self._chunk_text(text)
        print(f" Text split into {len(chunks)} chunk(s) for processing")

        summaries = []
        for i, chunk in enumerate(chunks):
            if len(chunk.split()) < 20:
                continue  # Skip very short chunks

            # Add prefix for T5 models
            if "t5" in self.model_name.lower():
                chunk = "summarize: " + chunk

            # DYNAMIC LENGTH ADJUSTMENT: Prevent warnings for short inputs
            input_tok_len = len(self.tokenizer.encode(chunk))
            # Set max_length to half the input length if input is small
            dynamic_max = min(self.max_length, max(self.min_length + 20, input_tok_len // 2))
            dynamic_min = min(self.min_length, dynamic_max // 2)

            result = self.summarizer(
                chunk,
                max_length=dynamic_max,
                min_length=dynamic_min,
                do_sample=False,
                num_beams=2,  # SPEED OPTIMIZATION: Reduced from 4 to 2 (Much faster, similar accuracy)
                length_penalty=2.0,
                no_repeat_ngram_size=3
            )
            summaries.append(result[0]["summary_text"])
            print(f"  ✓ Chunk {i+1}/{len(chunks)} summarized")

        # If multiple chunks, do a final consolidation
        if len(summaries) > 1:
            combined = " ".join(summaries)
            if "t5" in self.model_name.lower():
                combined = "summarize: " + combined

            # Consolidated max_length
            input_tok_len = len(self.tokenizer.encode(combined))
            dynamic_max = min(self.max_length, max(self.min_length + 20, input_tok_len // 2))

            final_result = self.summarizer(
                combined,
                max_length=dynamic_max,
                min_length=self.min_length,
                do_sample=False,
                num_beams=2 # SPEED OPTIMIZATION
            )
            final_summary = final_result[0]["summary_text"]
        else:
            final_summary = summaries[0] if summaries else "No content to summarize."

        elapsed = time.time() - start
        print(f" Summary generated in {elapsed:.1f}s")

        return {
            "summary": final_summary,
            "chunk_summaries": summaries,
            "chunks_processed": len(chunks),
            "input_word_count": len(text.split()),
            "summary_word_count": len(final_summary.split()),
            "compression_ratio": round(
                len(text.split()) / max(len(final_summary.split()), 1), 1
            ),
            "time_taken": round(elapsed, 2)
        }

    def _chunk_text(self, text, overlap_sentences=2):
        """
        Split long text into chunks that fit within model's max input length.
        
        Args:
            text: Input text
            overlap_sentences: Number of sentences to overlap between chunks
            
        Returns:
            list of text chunks
        """
        # Tokenize to check length
        tokens = self.tokenizer.encode(text, add_special_tokens=False)

        if len(tokens) <= self.max_input_length - 50:
            return [text]

        # Split by sentences
        sentences = text.replace('! ', '.\n').replace('? ', '.\n').replace('. ', '.\n').split('\n')
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sent_tokens = len(self.tokenizer.encode(sentence, add_special_tokens=False))

            if current_length + sent_tokens > self.max_input_length - 100:
                # Save current chunk
                chunks.append(" ".join(current_chunk))
                # Start new chunk with overlap
                current_chunk = current_chunk[-overlap_sentences:] if overlap_sentences else []
                current_length = sum(
                    len(self.tokenizer.encode(s, add_special_tokens=False))
                    for s in current_chunk
                )

            current_chunk.append(sentence)
            current_length += sent_tokens

        # Add remaining
        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def summarize_by_speaker(self, labeled_segments):
        """
        Generate per-speaker summaries.
        
        Args:
            labeled_segments: List of segments with speaker labels
            
        Returns:
            dict mapping speaker → summary
        """
        # Group text by speaker
        speaker_texts = {}
        for seg in labeled_segments:
            speaker = seg.get("speaker", "UNKNOWN")
            if speaker not in speaker_texts:
                speaker_texts[speaker] = []
            speaker_texts[speaker].append(seg["text"])

        # Summarize each speaker's contributions
        speaker_summaries = {}
        for speaker, texts in speaker_texts.items():
            combined = " ".join(texts)
            if len(combined.split()) > 30:  # Only summarize if enough content
                result = self.summarize(combined)
                speaker_summaries[speaker] = result["summary"]
            else:
                speaker_summaries[speaker] = combined

        return speaker_summaries
