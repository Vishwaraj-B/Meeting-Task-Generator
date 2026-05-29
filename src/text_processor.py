"""
Module 4: Text Cleaning & Processing using spaCy
Cleans raw transcript text, removes filler words, fixes grammar.
"""

import spacy
import re
import time


class TextProcessor:
    """Cleans and processes raw transcription text using spaCy NLP."""

    # Common filler words and disfluencies in speech
    FILLER_WORDS = {
        "um", "uh", "uhm", "ah", "er", "hmm", "hm", "mm",
        "like", "basically", "actually", "literally", "honestly",
        "you know", "i mean", "sort of", "kind of", "right"
    }

    def __init__(self, model_name="en_core_web_sm"):
        """
        Initialize spaCy NLP processor.
        
        Args:
            model_name: spaCy model to use
        """
        print(f" Loading spaCy model '{model_name}'...")
        start = time.time()

        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"  Model '{model_name}' not found. Downloading...")
            spacy.cli.download(model_name)
            self.nlp = spacy.load(model_name)

        print(f" spaCy model loaded in {time.time()-start:.1f}s")

    def clean_transcript(self, text):
        """
        Full cleaning pipeline for raw transcript text.
        
        Args:
            text: Raw transcript string
            
        Returns:
            dict with 'cleaned_text', 'sentences', 'stats'
        """
        print(" Cleaning transcript with spaCy...")

        original_length = len(text.split())

        # Step 1: Basic text normalization
        text = self._normalize_text(text)

        # Step 2: Remove filler words
        text = self._remove_fillers(text)

        # Step 3: Process with spaCy
        doc = self.nlp(text)

        # Step 4: Fix sentence boundaries and capitalization
        sentences = self._fix_sentences(doc)

        # Step 5: Join back
        cleaned_text = " ".join(sentences)

        cleaned_length = len(cleaned_text.split())

        stats = {
            "original_word_count": original_length,
            "cleaned_word_count": cleaned_length,
            "words_removed": original_length - cleaned_length,
            "reduction_percent": round(
                (1 - cleaned_length / max(original_length, 1)) * 100, 1
            ),
            "num_sentences": len(sentences),
            "entities_found": len(doc.ents)
        }

        print(f" Cleaning complete: {stats['original_word_count']} → "
              f"{stats['cleaned_word_count']} words "
              f"({stats['reduction_percent']}% reduction)")

        return {
            "cleaned_text": cleaned_text,
            "sentences": sentences,
            "entities": [
                {"text": ent.text, "label": ent.label_}
                for ent in doc.ents
            ],
            "stats": stats
        }

    def _normalize_text(self, text):
        """Basic text normalization."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove repeated words (stuttering)
        text = re.sub(r'\b(\w+)(\s+\1){1,}\b', r'\1', text, flags=re.IGNORECASE)

        # Fix common speech-to-text artifacts
        text = re.sub(r'\[.*?\]', '', text)  # Remove [inaudible], [noise], etc.
        text = re.sub(r'\(.*?\)', '', text)  # Remove (unclear), etc.

        return text.strip()

    def _remove_fillers(self, text):
        """Remove filler words and disfluencies."""
        for filler in sorted(self.FILLER_WORDS, key=len, reverse=True):
            # Use word boundary matching
            pattern = r'\b' + re.escape(filler) + r'\b'
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)

        # Clean up extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _fix_sentences(self, doc):
        """Fix sentence boundaries and capitalization using spaCy."""
        sentences = []
        for sent in doc.sents:
            s = sent.text.strip()
            if len(s) > 2:  # Skip very short fragments
                # Capitalize first letter
                s = s[0].upper() + s[1:]

                # Ensure ends with punctuation
                if s[-1] not in '.!?':
                    s += '.'

                sentences.append(s)

        return sentences

    def extract_key_phrases(self, text, top_n=10):
        """
        Extract key noun phrases from text.
        
        Args:
            text: Input text
            top_n: Number of top phrases to return
            
        Returns:
            list of key phrases
        """
        doc = self.nlp(text)

        # Extract noun chunks
        phrases = {}
        for chunk in doc.noun_chunks:
            phrase = chunk.text.lower().strip()
            if len(phrase.split()) >= 2:  # Multi-word phrases only
                phrases[phrase] = phrases.get(phrase, 0) + 1

        # Sort by frequency
        sorted_phrases = sorted(phrases.items(), key=lambda x: x[1], reverse=True)
        return [p[0] for p in sorted_phrases[:top_n]]

    def clean_speaker_segments(self, labeled_segments):
        """
        Clean individual speaker segments.
        
        Args:
            labeled_segments: List of segments with speaker labels
            
        Returns:
            Cleaned segments
        """
        cleaned = []
        for seg in labeled_segments:
            clean_result = self.clean_transcript(seg["text"])
            cleaned.append({
                **seg,
                "text": clean_result["cleaned_text"],
                "original_text": seg["text"]
            })
        return cleaned
