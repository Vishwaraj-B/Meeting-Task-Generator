"""
Streamlit Web App for Meeting Task Generator
Run: streamlit run app.py
"""

import streamlit as st
import os
import sys
import json
import tempfile
import time
import builtins
import altair as alt
import pandas as pd

# Fix for Windows console emoji crashes
_original_print = builtins.print
def safe_print(*args, **kwargs):
    try:
        _original_print(*args, **kwargs)
    except UnicodeEncodeError:
        # If terminal doesn't support the emoji/character, replace it safely
        safe_args = [str(arg).encode('ascii', 'ignore').decode('ascii') for arg in args]
        _original_print(*safe_args, **kwargs)
builtins.print = safe_print

# Add project src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))


# Results display
def _display_results(results):
    """Display pipeline results in the Streamlit UI."""
    stages = results.get("stages", {})

    # Stats row
    st.markdown("---")
    cols = st.columns(4)

    with cols[0]:
        st.markdown('<div class="stat-box">', unsafe_allow_html=True)
        word_count = stages.get("text_cleaning", {}).get("stats", {}).get(
            "cleaned_word_count", "—"
        )
        st.metric("Words Processed", word_count)
        st.markdown('</div>', unsafe_allow_html=True)

    with cols[1]:
        st.markdown('<div class="stat-box">', unsafe_allow_html=True)
        n_actions = len(stages.get("action_items", {}).get("action_items", []))
        st.metric("Action Items", n_actions)
        st.markdown('</div>', unsafe_allow_html=True)

    with cols[2]:
        st.markdown('<div class="stat-box">', unsafe_allow_html=True)
        compression = stages.get("summarization", {}).get("compression_ratio", "—")
        st.metric("Compression Ratio", f"{compression}x")
        st.markdown('</div>', unsafe_allow_html=True)

    with cols[3]:
        st.markdown('<div class="stat-box">', unsafe_allow_html=True)
        proc_time = results.get("total_processing_time", "—")
        st.metric("Processing Time", f"{proc_time}s")
        st.markdown('</div>', unsafe_allow_html=True)

    # Summary
    st.markdown("### Meeting Summary")
    summary = stages.get("summarization", {}).get("summary", "N/A")
    st.success(summary)

    # Two columns: Key Phrases + Entities
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### Key Topics")
        phrases = stages.get("text_cleaning", {}).get("key_phrases", [])
        if phrases:
            for p in phrases[:8]:
                st.markdown(f"• **{p}**")
        else:
            st.info("No key phrases found.")

    with col_right:
        st.markdown("### Named Entities")
        entities = stages.get("action_items", {}).get("entities", {})
        if entities:
            for category, items in entities.items():
                if items:
                    st.markdown(f"**{category.title()}:** {', '.join(items)}")
        else:
            st.info("No entities found.")

    # Action Items Dashboard
    st.markdown("### Action Items Dashboard")
    action_items = stages.get("action_items", {}).get("action_items", [])
    deadlines = stages.get("action_items", {}).get("deadlines", [])

    if action_items:
        import pandas as pd
        
        # Visualization
        st.markdown("### Meeting Composition")
        chart_col, data_col = st.columns([1.2, 1])
        
        table_data = []
        priorities = {"HIGH": 0, "MEDIUM": 0, "NORMAL": 0}
        
        for item in action_items:
            # ... existing logic ...
            p = item.get("priority", "NORMAL").upper()
            priorities[p] = priorities.get(p, 0) + 1
            
            task_text = item.get("task", "")
            task_deadline = "—"
            for dl in deadlines:
                if str(dl['deadline']).lower() in task_text.lower() or str(dl.get('context', '')).strip().lower() in task_text.lower():
                    task_deadline = dl['deadline']
                    break

            table_data.append({
                "Assigner (Speaker)": item.get("speaker", "Unknown") if item.get("speaker") else "Unknown",
                "Assigned To": item.get("assignee", "Unassigned") if item.get("assignee") else "Unassigned",
                "Task": task_text,
                "Deadline": task_deadline,
                "Priority": p
            })

        df = pd.DataFrame(table_data)
        
        with chart_col:
            # Priority Donut Chart
            priority_df = pd.DataFrame([{"Priority": k, "Count": v} for k, v in priorities.items() if v > 0])
            if not priority_df.empty:
                chart = alt.Chart(priority_df).mark_arc(innerRadius=50, stroke="#fff").encode(
                    theta=alt.Theta(field="Count", type="quantitative"),
                    color=alt.Color(field="Priority", type="nominal", 
                                    scale=alt.Scale(domain=["HIGH", "MEDIUM", "NORMAL"], 
                                                 range=["#ef4444", "#f59e0b", "#22c55e"])),
                    tooltip=["Priority", "Count"]
                ).properties(height=300).configure_view(strokeOpacity=0)
                st.altair_chart(chart, use_container_width=True)

        with data_col:
            st.markdown("<br>", unsafe_allow_html=True)
            st.write("#### Action Item Breakdown")
            st.write(f"The AI detected **{len(action_items)}** total tasks. High-priority items require immediate attention.")
            for p, count in priorities.items():
                if count > 0:
                    color = "#ef4444" if p == "HIGH" else "#f59e0b" if p == "MEDIUM" else "#22c55e"
                    st.markdown(f"<span style='color:{color}; font-weight:bold;'>● {p}:</span> {count} tasks", unsafe_allow_html=True)

        # Render table
        st.markdown("---")
        st.dataframe(
            df,
            use_container_width=True,
            column_config={
                "Assigner (Speaker)": st.column_config.TextColumn("Assigner", width="medium"),
                "Assigned To": st.column_config.TextColumn("Assigned To", width="medium"),
                "Task": st.column_config.TextColumn("Task", width="large"),
                "Deadline": st.column_config.TextColumn("Deadline", width="medium"),
                "Priority": st.column_config.TextColumn("Priority", width="small")
            },
            hide_index=True
        )
    else:
        st.info("No action items detected.")

    # Deadlines
    if deadlines:
        st.markdown("### Detected Deadlines")
        cols = st.columns(min(len(deadlines), 3))
        for i, dl in enumerate(deadlines):
            with cols[i % 3]:
                st.markdown(f"""
                <div style="background:rgba(99, 102, 241, 0.1); border-left:4px solid #6366f1; padding:10px; border-radius:8px; margin-bottom:10px;">
                    <b style="color:#818cf8;">⏰ {dl['deadline']}</b><br>
                    <small style="color:#94a3b8;">{dl.get('context', 'Timeline')}</small>
                </div>
                """, unsafe_allow_html=True)

    # Cleaned Transcript (expandable)
    with st.expander("View Cleaned Transcript"):
        cleaned = stages.get("text_cleaning", {}).get("cleaned_text", "N/A")
        st.text_area("", value=cleaned, height=300, disabled=True,
                    key="cleaned_transcript_display")

    # Raw JSON (expandable)
    with st.expander("View Raw JSON Results"):
        st.json(results)

# Page config
st.set_page_config(
    page_title="Meeting Task Generator | AI Pipeline",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        font-family: 'Outfit', sans-serif;
        color: #e2e8f0;
    }

    /* Glassmorphism Cards */
    .st-emotion-cache-12w0qpk, .result-card, .stat-box {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.3s ease;
    }

    .stat-box:hover {
        transform: translateY(-5px);
        border-color: #6366f1;
    }

    .main-header {
        position: relative;
        overflow: hidden;
        border-radius: 24px;
        margin-bottom: 2.5rem;
        border: 1px solid rgba(255,255,255,0.1);
    }

    .header-overlay {
        background: linear-gradient(to right, rgba(15, 23, 42, 0.9), rgba(15, 23, 42, 0.4));
        padding: 3rem;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .header-overlay h1 {
        margin: 0;
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(to right, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .header-overlay p {
        margin: 0.8rem 0 0;
        color: #94a3b8;
        font-size: 1.2rem;
        letter-spacing: 0.5px;
    }

    /* Pulse Animation for Stages */
    @keyframes pulse {
        0% { opacity: 0.5; }
        50% { opacity: 1; text-shadow: 0 0 10px #6366f1; }
        100% { opacity: 0.5; }
    }
    .processing-text {
        animation: pulse 1.5s infinite;
        color: #818cf8;
        font-weight: 600;
    }

    /* Sidebar Tweaks */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.8);
        border-right: 1px solid rgba(255,255,255,0.05);
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        border-radius: 12px;
        background-color: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.05);
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(99, 102, 241, 0.2) !important;
        border-color: #6366f1 !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)


# Header
st.markdown("""
<div class="main-header">
    <div class="header-overlay">
        <h1>🎙️ Meeting Task Generator</h1>
        <p>AI-Powered Analysis • Deep Learning Pipeline • End-to-End Insights</p>
    </div>
</div>
""", unsafe_allow_html=True)


# Sidebar config
with st.sidebar:
    st.header("⚙️ Configuration")

    whisper_model = st.selectbox(
        "Whisper Model",
        ["tiny", "base", "small", "medium", "large"],
        index=1,
        help="Larger models are more accurate but slower"
    )

    summarizer_model = st.selectbox(
        "Summarization Model",
        ["facebook/bart-large-cnn", "t5-small", "t5-base",
         "philschmid/bart-large-cnn-samsum"],
        index=0
    )

    use_diarization = st.checkbox(
        "Enable Speaker Diarization",
        value=False,
        help="Requires HuggingFace token & pyannote access"
    )

    if use_diarization:
        hf_token = st.text_input("HuggingFace Token", type="password")
        num_speakers = st.number_input("Known # of speakers (0=auto)", 0, 20, 0)
    else:
        hf_token = None
        num_speakers = None

    use_zero_shot = st.checkbox(
        "Use Zero-Shot Classification",
        value=False,
        help="Better action item detection (downloads 1.6GB model - requires 16GB RAM)"
    )

    st.divider()
    st.markdown("**Pipeline Stages:**")
    st.markdown("""
    1. Audio Loading
    2. Whisper Transcription
    3. 🎤 Speaker Diarization
    4. spaCy Text Cleaning
    5. BART/T5 Summarization
    6. Action Item Extraction
    """)


# Main content
tab1, tab2, tab3 = st.tabs(["📤 Upload Audio", "📝 Paste Transcript", "AMI Dataset Demo"])


# Tab 1: Upload Audio
with tab1:
    st.subheader("Upload Meeting Audio")
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        help="Supported formats: WAV, MP3, FLAC, OGG, M4A"
    )

    if uploaded_file:
        st.audio(uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1]}")

        @st.cache_resource
        def get_pipeline(w_model, s_model, d_token, use_diar, use_zero):
            from meeting_pipeline import MeetingPipeline
            return MeetingPipeline(
                whisper_model=w_model,
                summarizer_model=s_model,
                hf_token=d_token,
                use_diarization=use_diar,
                use_zero_shot=use_zero
            )

        if st.button("🚀 Process Audio", type="primary", key="process_audio"):
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=f".{uploaded_file.name.split('.')[-1]}"
            ) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            try:
                with st.spinner("Initializing pipeline..."):
                    pipeline = get_pipeline(
                        whisper_model, 
                        summarizer_model, 
                        hf_token if use_diarization else None, 
                        use_diarization, 
                        use_zero_shot
                    )

                progress = st.progress(0, text="Starting pipeline...")

                progress.progress(10, text="Stage 1/6: Loading audio...")
                results = pipeline.process_audio_file(
                    tmp_path,
                    num_speakers=num_speakers if num_speakers and num_speakers > 0 else None,
                    save_results=False
                )
                progress.progress(100, text="Complete!")

                _display_results(results)

            except Exception as e:
                import traceback
                error_trace = traceback.format_exc()
                if "NoBackendError" in error_trace or "LibsndfileError" in error_trace:
                    st.error("❌ **Format Not Supported (Missing FFmpeg)**")
                    st.info(
                        "Your Windows computer does not have the `ffmpeg` codec installed, "
                        "which is required to decode `.m4a` and `.mp3` files.\n\n"
                        "**Quick Fix:** Please use an online converter to convert your file to `.wav` and upload the `.wav` file instead!"
                    )
                else:
                    st.error(f"❌ Error: {e}")
                    st.code(error_trace)
            finally:
                os.unlink(tmp_path)


# Tab 2: Paste Transcript
with tab2:
    st.subheader("Paste Meeting Transcript")

    sample_text = """Good morning everyone. Let's start the weekly standup. 
John, can you give us an update on the backend API?

Sure. So I've been working on the authentication module. 
I will finish the OAuth integration by Friday. 
We also need to update the database schema by next week.

Great. Sarah, what about the frontend?

The dashboard redesign is almost complete. I should have the prototype ready by tomorrow. 
Can someone review the UX mockups before Wednesday? 
Also, we need to schedule a meeting with the client by end of week.

Alright. Action items: John will complete OAuth by Friday, 
Sarah will deliver the prototype tomorrow. 
Mike, please set up the staging environment by Thursday.
Don't forget we have the deadline for the quarterly report due next Monday."""

    transcript_text = st.text_area(
        "Enter meeting transcript:",
        value=sample_text,
        height=300
    )

    if st.button("🚀 Process Transcript", type="primary", key="process_text"):
        if transcript_text.strip():
            try:
                with st.spinner("Initializing pipeline..."):
                    pipeline = get_pipeline(
                        whisper_model, 
                        summarizer_model, 
                        None, 
                        False, 
                        use_zero_shot
                    )

                with st.spinner("Processing transcript..."):
                    results = pipeline.process_text(transcript_text, save_results=False)

                _display_results(results)

            except Exception as e:
                st.error(f"❌ Error: {e}")
                import traceback
                st.code(traceback.format_exc())
        else:
            st.warning("Please enter a transcript first.")


# Tab 3: AMI Dataset Demo
with tab3:
    st.subheader("AMI Meeting Corpus Demo")
    st.info(
        "Load a sample from the AMI Meeting Corpus dataset from HuggingFace. "
        "This demonstrates the pipeline on real meeting data."
    )

    if st.button("📥 Load AMI Dataset Sample", key="load_ami"):
        try:
            with st.spinner("Loading AMI dataset from HuggingFace..."):
                from datasets import load_dataset
                dataset = load_dataset("edinburghcstr/ami", "ihm",
                                      split="train", streaming=True,
                                      trust_remote_code=True)
                sample = next(iter(dataset))

            st.success("✅ AMI sample loaded!")

            # Display sample info
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Meeting ID:**")
                st.code(sample.get("meeting_id", "N/A"))
            with col2:
                st.markdown("**Speaker:**")
                st.code(sample.get("speaker_id", "N/A"))

            if "audio" in sample:
                st.audio(sample["audio"]["array"],
                        sample_rate=sample["audio"]["sampling_rate"])

            if "text" in sample:
                st.markdown("**Transcript:**")
                st.text_area("", value=sample["text"], height=150,
                            disabled=True, key="ami_transcript")

        except Exception as e:
            st.warning(f"⚠️ HuggingFace audio dataset loading failed: {e}")
            st.info("Using fallback sample meeting transcript instead.")
            
            sample = {
                "meeting_id": "EN2002a_Fallback",
                "speaker_id": "Multiple",
                "text": "Good morning everyone. Let's start the weekly standup. John, can you give us an update on the backend API?\n\nSure. So I've been working on the authentication module. I will finish the OAuth integration by Friday. We also need to update the database schema by next week.\n\nGreat. Sarah, what about the frontend?\n\nThe dashboard redesign is almost complete. I should have the prototype ready by tomorrow. Can someone review the UX mockups before Wednesday? Also, we need to schedule a meeting with the client by end of week.\n\nAlright. Action items: John will complete OAuth by Friday, Sarah will deliver the prototype tomorrow. Mike, please set up the staging environment by Thursday. Don't forget we have the deadline for the quarterly report due next Monday."
            }
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Meeting ID:**")
                st.code(sample.get("meeting_id", "N/A"))
            with col2:
                st.markdown("**Speaker:**")
                st.code(sample.get("speaker_id", "N/A"))
                
            st.markdown("**Transcript:**")
            st.text_area("", value=sample["text"], height=160,
                        disabled=True, key="ami_transcript_fallback")


    # End of results


# Footer
st.markdown("---")
st.markdown(
    "<center><sub>Meeting Task Generator — Whisper · pyannote · spaCy · BART/T5 · Streamlit</sub></center>",
    unsafe_allow_html=True
)
