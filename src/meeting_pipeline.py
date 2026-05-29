"""
Meeting Task Generator - Complete Pipeline
Orchestrates all modules: Audio → Transcription → Diarization → Cleaning → Summary → Action Items
"""

import os
import json
import time
from datetime import datetime


class MeetingPipeline:
    """Runs a meeting recording through transcription, diarization, summarization, and action extraction."""

    def __init__(self,
                 whisper_model="base",
                 summarizer_model="facebook/bart-large-cnn",
                 spacy_model="en_core_web_sm",
                 hf_token=None,
                 use_diarization=True,
                 use_zero_shot=True):
        """
        Initialize the complete pipeline.
        
        Args:
            whisper_model: Whisper model size
            summarizer_model: HuggingFace summarization model
            spacy_model: spaCy model name
            hf_token: HuggingFace token for pyannote
            use_diarization: Whether to use speaker diarization
            use_zero_shot: Whether to use zero-shot classification
        """
        self.use_diarization = use_diarization

        print("Initializing pipeline...")
        overall_start = time.time()

        # Initialize modules
        from audio_handler import AudioHandler
        from transcriber import WhisperTranscriber
        from text_processor import TextProcessor
        from summarizer import MeetingSummarizer
        from action_extractor import ActionItemExtractor

        self.audio_handler = AudioHandler()
        self.transcriber = WhisperTranscriber(model_size=whisper_model)
        self.text_processor = TextProcessor(model_name=spacy_model)
        self.summarizer = MeetingSummarizer(model_name=summarizer_model)
        self.action_extractor = ActionItemExtractor(
            spacy_model=spacy_model, use_zero_shot=use_zero_shot
        )

        if use_diarization:
            from diarizer import SpeakerDiarizer
            self.diarizer = SpeakerDiarizer(hf_auth_token=hf_token)
        else:
            self.diarizer = None

        print(f"All modules loaded in {time.time()-overall_start:.1f}s")

    def process_audio_file(self, audio_path, num_speakers=None, save_results=True):
        """
        Process a meeting audio file through the full pipeline.
        
        Args:
            audio_path: Path to audio file
            num_speakers: Optional known number of speakers
            save_results: Whether to save results to JSON
            
        Returns:
            dict with all pipeline results
        """
        print(f"\nProcessing: {os.path.basename(audio_path)}")
        pipeline_start = time.time()

        results = {
            "input_file": audio_path,
            "timestamp": datetime.now().isoformat(),
            "stages": {}
        }

        # Load audio
        print("Loading audio...")
        audio_data, sr = self.audio_handler.load_audio(audio_path)
        audio_info = self.audio_handler.get_audio_info(audio_data, sr)
        results["stages"]["audio"] = audio_info

        # Transcription
        print("Transcribing speech...")
        # Pass raw numpy array to bypass Whisper's internal FFmpeg call
        transcript = self.transcriber.transcribe(audio_data)
        results["stages"]["transcription"] = {
            "full_text": transcript["full_text"],
            "num_segments": len(transcript["segments"]),
            "language": transcript["language"],
            "time_taken": transcript["transcription_time"]
        }

        # Speaker diarization
        print("Running speaker diarization...")

        labeled_segments = transcript["segments"]

        if self.diarizer:
            import torch
            # Convert to torch tensor for pyannote (shape: [channels, time])
            audio_tensor = torch.from_numpy(audio_data).unsqueeze(0)
            
            # Pass waveform dict to pyannote to bypass file-loading
            pyannote_input = {"waveform": audio_tensor, "sample_rate": sr}
            diarization_turns = self.diarizer.diarize(pyannote_input, num_speakers)
            labeled_segments = self.diarizer.assign_speakers_to_transcript(
                transcript["segments"], diarization_turns
            )
            results["stages"]["diarization"] = {
                "num_turns": len(diarization_turns),
                "speakers": list(set(t["speaker"] for t in diarization_turns)),
                "turns": diarization_turns[:20]  # First 20 turns
            }
        else:
            print("  Diarization skipped (disabled)")
            results["stages"]["diarization"] = {"status": "skipped"}

        # Text cleaning
        print("Cleaning transcript...")
        cleaned = self.text_processor.clean_transcript(transcript["full_text"])
        key_phrases = self.text_processor.extract_key_phrases(cleaned["cleaned_text"])

        results["stages"]["text_cleaning"] = {
            "cleaned_text": cleaned["cleaned_text"],
            "stats": cleaned["stats"],
            "key_phrases": key_phrases,
            "entities": cleaned["entities"]
        }

        # Summarization
        print("Generating summary...")
        summary_result = self.summarizer.summarize(cleaned["cleaned_text"])
        results["stages"]["summarization"] = summary_result

        # Action item extraction
        print("Extracting action items...")
        actions = self.action_extractor.extract_action_items(
            cleaned["cleaned_text"],
            labeled_segments=labeled_segments
        )
        results["stages"]["action_items"] = actions

        # Done
        total_time = time.time() - pipeline_start
        results["total_processing_time"] = round(total_time, 2)

        print(f"\nPipeline complete in {total_time:.1f}s")

        # Save results
        if save_results:
            output_path = os.path.join(
                os.path.dirname(audio_path),
                "outputs",
                f"meeting_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Results saved to: {output_path}")

        return results

    def process_text(self, meeting_text, save_results=True):
        """
        Process a pre-existing meeting transcript (no audio needed).
        Runs stages 4-6 only.
        
        Args:
            meeting_text: Raw meeting transcript text
            save_results: Whether to save results
            
        Returns:
            dict with pipeline results
        """
        print("\nProcessing text transcript...")
        start = time.time()

        results = {
            "input_type": "text",
            "timestamp": datetime.now().isoformat(),
            "stages": {}
        }

        # Clean
        print("Cleaning text...")
        cleaned = self.text_processor.clean_transcript(meeting_text)
        key_phrases = self.text_processor.extract_key_phrases(cleaned["cleaned_text"])
        results["stages"]["text_cleaning"] = {
            "cleaned_text": cleaned["cleaned_text"],
            "stats": cleaned["stats"],
            "key_phrases": key_phrases
        }

        # Summarize
        print("Summarizing...")
        summary = self.summarizer.summarize(cleaned["cleaned_text"])
        results["stages"]["summarization"] = summary

        # Extract actions
        print("Extracting action items...")
        actions = self.action_extractor.extract_action_items(cleaned["cleaned_text"])
        results["stages"]["action_items"] = actions

        results["total_processing_time"] = round(time.time() - start, 2)

        print(f"Done in {results['total_processing_time']:.1f}s")
        return results

    @staticmethod
    def print_results(results):
        """Pretty-print pipeline results."""
        print("\n--- Results ---")

        # Summary
        if "summarization" in results.get("stages", {}):
            summ = results["stages"]["summarization"]
            print(f"\nMEETING SUMMARY")
            print("-" * 40)
            print(summ.get("summary", "N/A"))
            print(f"\n  (Compression: {summ.get('compression_ratio', '?')}x, "
                  f"{summ.get('summary_word_count', '?')} words)")

        # Key Phrases
        if "text_cleaning" in results.get("stages", {}):
            phrases = results["stages"]["text_cleaning"].get("key_phrases", [])
            if phrases:
                print(f"\nKEY TOPICS")
                print("-" * 40)
                for i, phrase in enumerate(phrases[:8], 1):
                    print(f"  {i}. {phrase}")

        # Action Items
        if "action_items" in results.get("stages", {}):
            items = results["stages"]["action_items"].get("action_items", [])
            print(f"\nACTION ITEMS ({len(items)} found)")
            print("-" * 40)
            for i, item in enumerate(items, 1):
                priority = item.get("priority", "NORMAL")
                print(f"\n  {i}. [{priority}] {item['task']}")
                print(f"     Assignee: {item.get('assignee', 'Unassigned')}")
                print(f"     Speaker: {item.get('speaker', 'Unknown')}")
                print(f"     Confidence: {item.get('confidence', 0):.0%}")

            # Deadlines
            deadlines = results["stages"]["action_items"].get("deadlines", [])
            if deadlines:
                print(f"\nDEADLINES ({len(deadlines)} found)")
                print("-" * 40)
                for dl in deadlines:
                    print(f"  - {dl['deadline']}")

        # Diarization
        if "diarization" in results.get("stages", {}):
            diar = results["stages"]["diarization"]
            if diar.get("speakers"):
                print(f"\nSPEAKERS DETECTED")
                print("-" * 40)
                for speaker in diar["speakers"]:
                    print(f"  • {speaker}")

        print(f"\nTotal processing time: {results.get('total_processing_time', '?')}s")
        print("---")
