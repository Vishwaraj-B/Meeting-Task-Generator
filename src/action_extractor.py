"""
Module 6: Action Item Extraction using spaCy NER + Zero-Shot Classification
Extracts actionable tasks, deadlines, and assignees from meeting transcripts.
"""

import spacy
import re
import time
import torch


class ActionItemExtractor:
    """Extracts action items from meeting transcripts using NLP."""

    # Patterns that indicate action items
    ACTION_PATTERNS = [
        r"(?:I|we|you|he|she|they)\s+(?:will|shall|should|must|need to|have to|going to)\s+(.+?)(?:\.|$)",
        r"(?:please|kindly)\s+(.+?)(?:\.|$)",
        r"(?:action item|task|todo|to-do|to do)[:\s]+(.+?)(?:\.|$)",
        r"(?:make sure|ensure|don't forget|remember)\s+(?:to\s+)?(.+?)(?:\.|$)",
        r"(?:let's|let us)\s+(.+?)(?:\.|$)",
        r"(?:can you|could you|would you)\s+(.+?)(?:\.|$)",
        r"(?:assigned to|responsible for)\s+(.+?)(?:\.|$)",
        r"(?:deadline|due|by)\s+(.+?)(?:\.|$)",
        r"(?:follow up|follow-up)\s+(?:on|with)?\s*(.+?)(?:\.|$)",
        r"(?:schedule|plan|arrange|organize|set up)\s+(.+?)(?:\.|$)",
    ]

    # Keywords that strongly indicate action items
    ACTION_KEYWORDS = [
        "will", "shall", "should", "must", "need to", "have to",
        "going to", "plan to", "intend to", "deadline", "by tomorrow",
        "by next week", "by friday", "follow up", "take care of",
        "responsible for", "assigned to", "action item", "todo",
        "complete", "finish", "submit", "send", "prepare", "review",
        "schedule", "book", "arrange", "update", "create", "draft"
    ]

    def __init__(self, spacy_model="en_core_web_sm", use_zero_shot=True):
        """
        Initialize the action item extractor.
        
        Args:
            spacy_model: spaCy model for NER
            use_zero_shot: Whether to use zero-shot classification for better accuracy
        """
        print(" Loading Action Item Extractor...")
        start = time.time()

        # Load spaCy
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            spacy.cli.download(spacy_model)
            self.nlp = spacy.load(spacy_model)

        # Load zero-shot classifier (BERT-based)
        self.use_zero_shot = use_zero_shot
        self.classifier = None

        if use_zero_shot:
            try:
                from transformers import pipeline
                device = 0 if torch.cuda.is_available() else -1
                
                # SPEED OPTIMIZATION: Load in half-precision on GPU
                pipe_kwargs = {}
                if device == 0:
                    pipe_kwargs["torch_dtype"] = torch.float16
                    
                self.classifier = pipeline(
                    "zero-shot-classification",
                    model="facebook/bart-large-mnli",
                    device=device,
                    **pipe_kwargs
                )
                print(" Zero-shot classifier loaded")
            except Exception as e:
                print(f"  Zero-shot classifier unavailable: {e}")
                self.use_zero_shot = False

        print(f" Action Item Extractor ready in {time.time()-start:.1f}s")

    def extract_action_items(self, text, labeled_segments=None):
        """
        Extract action items from meeting transcript.
        
        Args:
            text: Full cleaned transcript text
            labeled_segments: Optional segments with speaker labels
            
        Returns:
            dict with 'action_items', 'deadlines', 'assignments'
        """
        print(" Extracting action items...")
        start = time.time()

        # Step 1: Split into sentences
        doc = self.nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10]

        # Step 2: Find action item candidates via regex patterns
        pattern_matches = self._extract_by_patterns(text)

        # Step 3: Classify sentences using zero-shot if available
        if self.use_zero_shot and self.classifier:
            classified_actions = self._classify_sentences(sentences)
        else:
            classified_actions = self._keyword_based_extraction(sentences)

        # Step 4: Extract entities (people, dates, orgs)
        entities = self._extract_entities(doc)

        # Step 5: Combine and deduplicate
        all_actions = self._combine_results(
            pattern_matches, classified_actions, entities, labeled_segments
        )

        # Step 6: Extract deadlines
        deadlines = self._extract_deadlines(text, doc)

        elapsed = time.time() - start
        print(f" Extracted {len(all_actions)} action items in {elapsed:.1f}s")

        return {
            "action_items": all_actions,
            "deadlines": deadlines,
            "entities": entities,
            "total_sentences_analyzed": len(sentences),
            "time_taken": round(elapsed, 2)
        }

    def _extract_by_patterns(self, text):
        """Extract action items using regex patterns while preserving full sentence context."""
        matches = []
        doc = self.nlp(text)
        
        for sent in doc.sents:
            sent_text = sent.text.strip()
            if len(sent_text) < 15:
                continue

            found_in_sent = False
            for pattern in self.ACTION_PATTERNS:
                if re.search(pattern, sent_text, re.IGNORECASE):
                    matches.append({
                        "text": sent_text,
                        "method": "pattern_matching",
                        "confidence": 0.8
                    })
                    found_in_sent = True
                    break 
        return matches

    def _classify_sentences(self, sentences, batch_size=8):
        """Use zero-shot classification to identify action items."""
        action_sentences = []

        candidate_labels = [
            "action item or task assignment",
            "general discussion or information",
            "question or clarification"
        ]

        # Process in batches
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]

            for sent in batch:
                if len(sent.split()) < 5:
                    continue

                result = self.classifier(
                    sent,
                    candidate_labels,
                    multi_label=False
                )

                # If classified as action item with high confidence
                if (result["labels"][0] == "action item or task assignment"
                        and result["scores"][0] > 0.5):
                    action_sentences.append({
                        "text": sent,
                        "method": "zero_shot_classification",
                        "confidence": round(result["scores"][0], 3)
                    })

        return action_sentences

    def _keyword_based_extraction(self, sentences):
        """Fallback: Extract action items using keyword matching."""
        actions = []
        for sent in sentences:
            sent_lower = sent.lower()
            score = sum(1 for kw in self.ACTION_KEYWORDS if kw in sent_lower)

            if score >= 2:  # At least 2 action keywords
                actions.append({
                    "text": sent,
                    "method": "keyword_matching",
                    "confidence": min(round(score * 0.15, 2), 0.95)
                })

        return actions

    def _extract_entities(self, doc):
        """Extract named entities relevant to action items."""
        entities = {
            "people": [],
            "dates": [],
            "organizations": [],
            "other": []
        }

        for ent in doc.ents:
            if ent.label_ == "PERSON":
                entities["people"].append(ent.text)
            elif ent.label_ in ("DATE", "TIME"):
                entities["dates"].append(ent.text)
            elif ent.label_ == "ORG":
                entities["organizations"].append(ent.text)

        # Deduplicate
        for key in entities:
            entities[key] = list(set(entities[key]))

        return entities

    def _extract_deadlines(self, text, doc):
        """Extract deadline-related information."""
        deadlines = []

        # Pattern-based deadline extraction
        deadline_patterns = [
            r"(?:by|before|until|due)\s+((?:next\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))",
            r"(?:by|before|until|due)\s+((?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:st|nd|rd|th)?)",
            r"(?:by|before|until|due)\s+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
            r"(?:by|before|until|due)\s+(end of (?:day|week|month|quarter|year))",
            r"(?:deadline|due date)[:\s]+(.+?)(?:\.|$)",
            r"(?:by|before|until)\s+(tomorrow|today|tonight)",
            r"by\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+evening",
            r"by\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+afternoon"
        ]

        for pattern in deadline_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                deadlines.append({
                    "deadline": match.strip(),
                    "context": text[max(0, text.lower().find(match.lower())-50):
                                   text.lower().find(match.lower())+len(match)+50].strip()
                })

        # --- FINAL DEDUPLICATION ---
        unique_deadlines = []
        seen_texts = set()
        for dl in deadlines:
            norm = dl["deadline"].lower().strip()
            if norm not in seen_texts:
                # Substring check to prevent "Thursday" and "Thursday Evening" redundancy
                is_sub = False
                for u in unique_deadlines:
                    if norm in u["deadline"].lower() or u["deadline"].lower() in norm:
                        # Keep the longer one
                        if len(norm) > len(u["deadline"]):
                            u["deadline"] = dl["deadline"]
                            u["context"] = dl["context"]
                        is_sub = True
                        break
                if not is_sub:
                    unique_deadlines.append(dl)
                    seen_texts.add(norm)

        return unique_deadlines

    def _combine_results(self, pattern_matches, classified, entities, labeled_segments):
        """Combine and deduplicate results from all methods with smart substring handling."""
        all_items = []
        
        # Merge and sort by confidence primarily, then length secondarily
        raw_list = pattern_matches + classified
        raw_list.sort(key=lambda x: (x["confidence"], len(x["text"])), reverse=True)

        for candidate in raw_list:
            cand_text = candidate["text"].strip()
            if len(cand_text) < 12: # Skip fragments
                continue
                
            # Smart deduplication: check if this is a substring of an existing item OR vice versa
            is_redundant = False
            for i, existing in enumerate(all_items):
                # If candidate is a substring of existing, skip it
                if cand_text.lower() in existing["task"].lower():
                    is_redundant = True
                    break
                # If existing is a substring of candidate, replace existing with candidate (longer is better)
                if existing["task"].lower() in cand_text.lower():
                    # Preserve the speaker/assignee if they were already found
                    all_items.pop(i)
                    break 
            
            if is_redundant:
                continue

            # Try to assign speaker from transcription segments
            speaker = "Unassigned"
            if labeled_segments:
                cand_lower = cand_text.lower()
                cand_words = set(re.findall(r'\w+', cand_lower))
                best_match = 0
                best_seg = None
                
                for seg in labeled_segments:
                    seg_text = seg.get("text", "").lower()
                    
                    # 1. Exact or substring match
                    if cand_lower in seg_text or seg_text in cand_lower:
                        speaker = seg.get("speaker", "Unassigned")
                        break
                        
                    # 2. Word overlap match (fallback because text cleaning removes fillers)
                    seg_words = set(re.findall(r'\w+', seg_text))
                    overlap = len(cand_words.intersection(seg_words))
                    if overlap > best_match:
                        best_match = overlap
                        best_seg = seg
                        
                # If exact match failed, use best word overlap (at least 50% of words)
                if speaker == "Unassigned" and best_seg and best_match >= max(3, len(cand_words) * 0.5):
                    speaker = best_seg.get("speaker", "Unassigned")

            # Smart Assignee Detection
            assignee = "Unassigned"
            people = entities.get("people", [])
            
            # Priority 1: Clear vocative or directive patterns
            assignee_patterns = [
                r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)[,\s]+(?:you\s+)?(?:have to|need to|must|will|shall|should|going to)",
                r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)[,\s]+your\s+responsibility\s+is\s+to",
                r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)[,\s]+(?:please|kindly|I\s+want\s+you\s+to|I'd\s+like\s+you\s+to)",
                r"(?:assign|assigned)\s+to\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
            ]
            
            detected = False
            for pat in assignee_patterns:
                m = re.search(pat, cand_text, re.IGNORECASE)
                if m:
                    assignee = m.group(1)
                    detected = True
                    break
            
            if not detected:
                # Priority 2: Anyone mentioned in the sentence who is in our people list
                for person in people:
                    if person.lower() in cand_text.lower():
                        assignee = person
                        break

            all_items.append({
                "task": cand_text,
                "confidence": candidate["confidence"],
                "method": candidate["method"],
                "speaker": speaker,
                "assignee": assignee,
                "priority": self._estimate_priority(cand_text)
            })

        return all_items

    def _estimate_priority(self, text):
        """Estimate priority of an action item."""
        text_lower = text.lower()

        high_priority = ["urgent", "asap", "immediately", "critical",
                        "today", "tonight", "right away", "must"]
        medium_priority = ["tomorrow", "this week", "soon", "should",
                          "important", "need to"]

        if any(kw in text_lower for kw in high_priority):
            return "HIGH"
        elif any(kw in text_lower for kw in medium_priority):
            return "MEDIUM"
        else:
            return "NORMAL"
