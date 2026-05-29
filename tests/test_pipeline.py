# -*- coding: utf-8 -*-
"""Quick end-to-end test of the Meeting Task Generator pipeline (text-only, stages 4-6)."""
import sys, os
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding='utf-8')

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

# Sample meeting transcript
SAMPLE_MEETING = """Good morning everyone. Let's start the weekly standup meeting.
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
Action items summary: John will complete OAuth by Friday,
Sarah will deliver the prototype tomorrow.
Mike, please set up the staging environment by Thursday."""

print("Running pipeline test (stages 4-6)...")

# Stage 4: Text Cleaning
print("\nLoading spaCy text processor...")
from text_processor import TextProcessor
tp = TextProcessor("en_core_web_sm")
cleaned = tp.clean_transcript(SAMPLE_MEETING)
print(f"  Cleaned: {cleaned['stats']['original_word_count']} -> {cleaned['stats']['cleaned_word_count']} words")
print(f"  Entities: {len(cleaned['entities'])}")
phrases = tp.extract_key_phrases(cleaned['cleaned_text'])
print(f"  Key phrases: {phrases[:5]}")

# Stage 5: Summarization
print("\nLoading BART summarizer...")
from summarizer import MeetingSummarizer
summ = MeetingSummarizer(model_name="facebook/bart-large-cnn", max_length=150, min_length=40)
result = summ.summarize(cleaned['cleaned_text'])
print(f"\n  SUMMARY: {result['summary']}")
print(f"  Compression: {result['compression_ratio']}x")

# Stage 6: Action Items
print("\nLoading action item extractor...")
from action_extractor import ActionItemExtractor
extractor = ActionItemExtractor(spacy_model="en_core_web_sm", use_zero_shot=False)
actions = extractor.extract_action_items(cleaned['cleaned_text'])

print(f"\n  ACTION ITEMS ({len(actions['action_items'])} found):")
for i, item in enumerate(actions['action_items'], 1):
    print(f"    {i}. [{item['priority']}] {item['task'][:70]}")
    print(f"       Assignee: {item['assignee']}, Confidence: {item['confidence']:.0%}")

if actions['deadlines']:
    print(f"\n  DEADLINES ({len(actions['deadlines'])} found):")
    for dl in actions['deadlines']:
        print(f"    - {dl['deadline']}")

print("\nAll stages passed.")
