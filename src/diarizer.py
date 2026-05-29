"""
Module 3: Speaker Diarization using pyannote.audio
Identifies WHO is speaking WHEN in a meeting recording.
"""

import torch
import numpy as np
import time
import os


class SpeakerDiarizer:
    """Performs speaker diarization to identify different speakers."""

    def __init__(self, hf_auth_token=None):
        """
        Initialize pyannote speaker diarization pipeline.
        
        Args:
            hf_auth_token: HuggingFace auth token (required for pyannote models)
                           Get yours at https://huggingface.co/settings/tokens
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hf_token = hf_auth_token or os.environ.get("HF_AUTH_TOKEN")
        self.pipeline = None

    def load_pipeline(self):
        """Load the pyannote diarization pipeline."""
        try:
            from pyannote.audio import Pipeline

            print(" Loading pyannote speaker diarization pipeline...")
            start = time.time()

            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token
            )
            self.pipeline.to(self.device)

            print(f" Diarization pipeline loaded in {time.time()-start:.1f}s")

        except Exception as e:
            print(f"  Could not load pyannote pipeline: {e}")
            print("  Will use fallback time-based speaker assignment.")
            self.pipeline = None

    def diarize(self, audio_file_path, num_speakers=None):
        """
        Perform speaker diarization on an audio file.
        
        Args:
            audio_file_path: Path to the audio file
            num_speakers: Optional known number of speakers
            
        Returns:
            list of dicts with 'speaker', 'start', 'end' for each speech turn
        """
        if self.pipeline is None:
            self.load_pipeline()

        if self.pipeline is None:
            print("  Using fallback diarization (no pyannote available)")
            return self._fallback_diarization(audio_file_path)

        print(" Running speaker diarization...")
        start = time.time()

        kwargs = {}
        if num_speakers:
            kwargs["num_speakers"] = num_speakers

        diarization = self.pipeline(audio_file_path, **kwargs)

        # Convert to list of speaker turns
        turns = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            turns.append({
                "speaker": speaker,
                "start": round(turn.start, 2),
                "end": round(turn.end, 2),
                "duration": round(turn.end - turn.start, 2)
            })

        elapsed = time.time() - start
        speakers = set(t["speaker"] for t in turns)

        print(f" Diarization complete in {elapsed:.1f}s")
        print(f" Detected {len(speakers)} speaker(s): {', '.join(sorted(speakers))}")
        print(f" Total speech turns: {len(turns)}")

        return turns

    def _fallback_diarization(self, audio_input):
        """
        Simple fallback: assign speakers based on pauses/segments.
        Used when pyannote is not available.
        """
        if isinstance(audio_input, dict):
            audio = audio_input["waveform"].squeeze().numpy()
            sr = audio_input["sample_rate"]
        else:
            import soundfile as sf
            audio, sr = sf.read(audio_input)

        if len(audio.shape) > 1:
            # Handle possible stereo
            audio = np.mean(audio, axis=1)

        duration = len(audio) / sr

        # Simple energy-based segmentation
        frame_length = int(0.5 * sr)  # 500ms frames
        turns = []
        current_speaker = "SPEAKER_00"
        segment_start = 0.0
        last_energy = 0.0
        speaker_toggle = False

        for i in range(0, len(audio) - frame_length, frame_length):
            frame = audio[i:i + frame_length]
            energy = float(np.sqrt(np.mean(frame ** 2)))
            frame_time = i / sr

            # Detect significant energy change → possible speaker change
            if abs(energy - last_energy) > 0.05 and energy > 0.01:
                if frame_time - segment_start > 1.0:  # min 1s segment
                    turns.append({
                        "speaker": current_speaker,
                        "start": round(segment_start, 2),
                        "end": round(frame_time, 2),
                        "duration": round(frame_time - segment_start, 2)
                    })
                    speaker_toggle = not speaker_toggle
                    current_speaker = f"SPEAKER_0{int(speaker_toggle)}"
                    segment_start = frame_time

            last_energy = energy

        # Add final segment
        if segment_start < duration:
            turns.append({
                "speaker": current_speaker,
                "start": round(segment_start, 2),
                "end": round(duration, 2),
                "duration": round(duration - segment_start, 2)
            })

        print(f" Fallback diarization: {len(turns)} segments, "
              f"{len(set(t['speaker'] for t in turns))} speakers")

        return turns

    def assign_speakers_to_transcript(self, transcript_segments, diarization_turns):
        """
        Merge Whisper transcript segments with speaker diarization.
        
        Args:
            transcript_segments: List of segments from Whisper
            diarization_turns: List of speaker turns from diarization
            
        Returns:
            List of segments with speaker labels assigned
        """
        labeled_segments = []

        for seg in transcript_segments:
            seg_mid = (seg["start"] + seg["end"]) / 2

            # Find the speaker turn that contains this segment's midpoint
            best_speaker = "UNKNOWN"
            best_overlap = 0

            for turn in diarization_turns:
                # Calculate overlap
                overlap_start = max(seg["start"], turn["start"])
                overlap_end = min(seg["end"], turn["end"])
                overlap = max(0, overlap_end - overlap_start)

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = turn["speaker"]

            labeled_segments.append({
                **seg,
                "speaker": best_speaker
            })

        return labeled_segments
