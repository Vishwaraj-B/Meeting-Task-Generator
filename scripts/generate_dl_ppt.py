# -*- coding: utf-8 -*-
"""
Humanized & Descriptive Seminar PPT — Meeting Task Generator
14 Detailed Slides designed to be read directly during a presentation.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
import os

# --- PATHS ---
PROJECT_DIR = r'c:\Users\Vedant\Desktop\dl project'
OUTPUT_PPT = os.path.join(PROJECT_DIR, 'Meeting_Task_Generator_Final_Seminar_v4.pptx')
LOGO = r'c:\Users\Vedant\Desktop\seminar work\figures\mitwpu_logo.png' 
BANNER_PATH = r'C:\Users\Vedant\.gemini\antigravity\brain\12938c24-8a2a-489c-845c-68652a86ca5f\ai_meeting_dashboard_banner_v2_png_1776353040944.png'
UI_SCREENSHOT = r'C:\Users\Vedant\.gemini\antigravity\brain\12938c24-8a2a-489c-845c-68652a86ca5f\media__1776354704302.png'


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Color palette
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
BLACK     = RGBColor(0x1A, 0x1A, 0x2E)
DBLUE     = RGBColor(0x0D, 0x47, 0xA1)
MBLUE     = RGBColor(0x1E, 0x88, 0xE5)
LBLUE     = RGBColor(0xE3, 0xF2, 0xFD)
NAVY      = RGBColor(0x0C, 0x1E, 0x3C)
DGRAY     = RGBColor(0x33, 0x33, 0x33)
MGRAY     = RGBColor(0x66, 0x66, 0x66)
LGRAY     = RGBColor(0xF5, 0xF5, 0xF5)
ORANGE    = RGBColor(0xE6, 0x7E, 0x22)
GREEN     = RGBColor(0x27, 0xAE, 0x60)
RED       = RGBColor(0xC0, 0x39, 0x2B)
TEAL      = RGBColor(0x00, 0x89, 0x7B)
GOLD      = RGBColor(0xF4, 0x9F, 0x0A)

# Helper functions
def add_bg(slide, color=WHITE):
    bg = slide.background; f = bg.fill; f.solid(); f.fore_color.rgb = color

def rect(slide, l, t, w, h, color):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, w, h)
    s.fill.solid(); s.fill.fore_color.rgb = color; s.line.fill.background(); return s

def tb(slide, l, t, w, h):
    return slide.shapes.add_textbox(l, t, w, h).text_frame

def st(tf, text, sz=18, color=DGRAY, bold=False, align=PP_ALIGN.LEFT, font='Calibri'):
    tf.clear(); tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = text; p.font.size = Pt(sz); p.font.color.rgb = color
    p.font.bold = bold; p.font.name = font; p.alignment = align; return p

def ap(tf, text, sz=16, color=DGRAY, bold=False, align=PP_ALIGN.LEFT, font='Calibri', sp=Pt(4)):
    p = tf.add_paragraph(); p.text = text; p.font.size = Pt(sz); p.font.color.rgb = color
    p.font.bold = bold; p.font.name = font; p.alignment = align; p.space_after = sp; return p

def bullet(tf, text, sz=16, color=DGRAY, sp=Pt(5)):
    p = tf.add_paragraph(); p.text = f'–  {text}'; p.font.size = Pt(sz); p.font.color.rgb = color
    p.font.name = 'Calibri'; p.space_after = sp; p.space_before = Pt(2); return p

def slide_footer(slide, num):
    rect(slide, Inches(0), Inches(7.1), Inches(13.333), Inches(0.4), NAVY)
    tf = tb(slide, Inches(0.5), Inches(7.12), Inches(8), Inches(0.35))
    st(tf, 'MITWPU | Dept. of Computer Engineering & Technology | Meeting Task Gen 2026', sz=9, color=WHITE)
    tf = tb(slide, Inches(11.5), Inches(7.12), Inches(1.5), Inches(0.35))
    st(tf, f'{num}', sz=10, color=WHITE, align=PP_ALIGN.RIGHT, bold=True)

def title_bar(slide, title_text, subtitle_text=None):
    rect(slide, Inches(0), Inches(0), Inches(13.333), Inches(1.15), NAVY)
    tf = tb(slide, Inches(0.6), Inches(0.15), Inches(12), Inches(0.6))
    st(tf, title_text, sz=28, color=WHITE, bold=True)
    if subtitle_text:
        tf = tb(slide, Inches(0.6), Inches(0.7), Inches(12), Inches(0.4))
        st(tf, subtitle_text, sz=14, color=RGBColor(0xBB, 0xDE, 0xFB))
    rect(slide, Inches(0), Inches(1.15), Inches(13.333), Pt(3), GOLD)

# --- Slide 1: Title
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, NAVY)
rect(s, Inches(0), Inches(0), Inches(13.333), Pt(5), GOLD)
rect(s, Inches(0), Inches(7.3), Inches(13.333), Inches(0.2), DBLUE)

if os.path.exists(LOGO):
    s.shapes.add_picture(LOGO, Inches(0.6), Inches(0.4), Inches(2.8))

tf = tb(s, Inches(0.6), Inches(1.8), Inches(8), Inches(0.6))
st(tf, 'Project Seminar Presentation', sz=18, color=RGBColor(0xBB, 0xDE, 0xFB))

tf = tb(s, Inches(0.6), Inches(2.4), Inches(9), Inches(1.8))
st(tf, 'Meeting Task Generator:\nYour AI-Powered Secretary', sz=36, color=WHITE, bold=True)

rect(s, Inches(0.6), Inches(4.3), Inches(4), Pt(3), GOLD)

tf = tb(s, Inches(0.6), Inches(4.7), Inches(6), Inches(2.2))
st(tf, 'Developed by:', sz=13, color=RGBColor(0x90, 0xCA, 0xF9))
ap(tf, 'Vedant Gupta', sz=22, color=WHITE, bold=True, sp=Pt(2))
ap(tf, 'T.Y. B.Tech, Computer Science & Engineering', sz=13, color=RGBColor(0x90, 0xCA, 0xF9), sp=Pt(12))

# --- Slide 2: Contents
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, 'Contents: What We Will Cover Today')
tf = tb(s, Inches(0.8), Inches(1.5), Inches(5.5), Inches(5.5)); st(tf, '', sz=4)

items = ['1. The Problem: Why do we need this?', '2. Our Solution: The AI Secretary', '3. How It Works: The 6-Step Pipeline', 
         '4. Step 1 & 2: Hearing the Audio (Whisper)', '5. Step 3: Figuring Out Who Spoke (Pyannote)', 
         '6. Step 4: Cleaning Up the Mess (spaCy)', '7. Step 5: Writing a Smart Summary (BART)', 
         '8. Step 6: Finding the Action Items', '9. The Dashboard Interface', 
         '10. Challenges We Overcame', '11. Conclusion & Future Scope']
for item in items: ap(tf, item, sz=16, color=DGRAY, sp=Pt(8))

if os.path.exists(BANNER_PATH):
    s.shapes.add_picture(BANNER_PATH, Inches(7.2), Inches(2.5), Inches(5.5))
slide_footer(s, 2)

# --- Slide 3: Problem Statement
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '1. The Problem: Why do we need this project?')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12.0), Inches(5.5))
st(tf, 'Corporate meetings take up too much time, and we forget everything anyway.', sz=18, color=NAVY, bold=True)
bullet(tf, 'We spend a lot of time in meetings: Software Engineers and managers easily spend up to 30% of their week just sitting in meetings.', 16)
bullet(tf, 'We forget the details: Studies show that within 24 hours, people forget nearly 90% of what was spoken unless they take great notes.', 16)
bullet(tf, 'Taking manual notes is distracting: If you are busy writing down the "Minutes of the Meeting", you can not actively participate in the actual discussion.', 16)
bullet(tf, 'The Accountability Gap: Often, people promise to do a task ("I will finish the backend by Friday"), but because it isn\'t written down properly, nobody follows up.', 16)

slide_footer(s, 3)

# --- Slide 4: Our Solution
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '2. Our Solution: The AI-Powered Secretary')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12.0), Inches(5.5))
st(tf, 'We built an automated system to completely replace manual note-taking.', sz=18, color=NAVY, bold=True)
bullet(tf, 'What it is: A complete, end-to-end Deep Learning software application.', 16)
bullet(tf, 'What it does: You upload a recording of your meeting (audio file). The AI listens to it, figures out who is talking, cleans up the text, and writes a professional summary.', 16)
bullet(tf, 'The "Action Engine": The best feature is that the AI automatically extracts a fully organized table of "Tasks", who is assigned to them, and what the deadline is.', 16)

ap(tf, '\nOur Goal: To make sure you never have to manually write meeting minutes ever again.', sz=18, color=DBLUE, bold=True)

slide_footer(s, 4)

# --- Slide 5: 6-Step Pipeline
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '3. How It Works: The 6-Step Pipeline Flow')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(7.0), Inches(5.5))
st(tf, 'Our system hands the data off from one AI model to the next:', sz=18, color=DBLUE, bold=True)
bullet(tf, 'Step 1 | Prep Work: The audio file is normalized so the AI can hear it clearly.', 14)
bullet(tf, 'Step 2 | Transcription: Let\'s turn the speaking voices into raw text.', 14)
bullet(tf, 'Step 3 | Diarization: Let\'s figure out who was speaking and at what time.', 14)
bullet(tf, 'Step 4 | Cleanup: Let\'s remove the "ums" and "ahs" from the text.', 14)
bullet(tf, 'Step 5 | Summary: Let\'s read the clean text and write a short, smart summary.', 14)
bullet(tf, 'Step 6 | Action Items: Let\'s scan the text to find any promised deadlines.', 14)

# Render PPT Diagram
y_pos = Inches(1.5)
stages = ["1. FFmpeg (Audio)", "2. Whisper (Text)", "3. Pyannote (Speakers)", "4. spaCy (Clean NLP)", "5. BART (Summary)", "6. Zero-Shot (Tasks)"]
for i, stage in enumerate(stages):
    # Diagram box
    rect(s, Inches(7.5), y_pos + Inches(i * 0.8), Inches(4.5), Inches(0.6), DBLUE)
    tf2 = tb(s, Inches(7.5), y_pos + Inches(i * 0.8) + Inches(0.1), Inches(4.5), Inches(0.4))
    st(tf2, stage, sz=18, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    # Down arrow
    if i < 5:
        rect(s, Inches(9.65), y_pos + Inches(i * 0.8) + Inches(0.6), Inches(0.2), Inches(0.2), GOLD)


slide_footer(s, 5)

# --- Slide 6: Whisper
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '4. Step 1 & 2: Hearing the Audio (OpenAI Whisper)')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12.0), Inches(5.5))
st(tf, 'How do we translate messy human speech into text?', sz=18, color=NAVY, bold=True)

bullet(tf, 'First, we take your audio file and standardize it (down to a format called 16kHz Mono). This removes a lot of background digital noise.', 16)
bullet(tf, 'We use a model called OpenAI Whisper to transcribe the audio into words.', 16)
bullet(tf, 'Why Whisper? Traditional systems (like Google Speech) get very confused by background noise or strong accents. Whisper was trained on 680,000 hours of noisy internet audio, making it extremely robust.', 16)
bullet(tf, 'It also has "contextual memory", meaning if the audio is muffled, it will guess the missing word based on the logical context of the sentence.', 16)

slide_footer(s, 6)

# --- Slide 7: Pyannote
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '5. Step 3: Figuring Out Who Spoke (Pyannote)')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12.0), Inches(5.5))
st(tf, 'We need to answer the question: "Who exactly is talking right now?"', sz=18, color=NAVY, bold=True)

bullet(tf, 'We use an advanced acoustic process called "Speaker Diarization".', 16)
bullet(tf, 'How it works: The AI analyzes the pitch and the physical shape of a person\'s vocal tract to create a unique "voice-print" vector.', 16)
bullet(tf, 'It then groups similar voices together. Even if we don\'t supply the people\'s names, it can successfully label the timeline as "SPEAKER_00" and "SPEAKER_01".', 16)
bullet(tf, 'Why this is critical: If someone promises to finish a project by Friday, the system needs to know which specific speaker made that promise to hold them accountable.', 16)

slide_footer(s, 7)


# --- Slide 8: NLP
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '6. Step 4: Cleaning Up the Mess (spaCy NLP)')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12.0), Inches(5.5))
st(tf, 'Raw human speech is rarely perfect. We have to tidy it up.', sz=18, color=NAVY, bold=True)

bullet(tf, 'Filtering out the "Ums" and "Ahs": Before we summarize anything, we use a library called spaCy to analyze grammar.', 16)
bullet(tf, 'We instruct the program to automatically remove filler words (like "essentially", "um", "you know") without actually changing the original intent of the sentence.', 16)
bullet(tf, 'Entity Recognition: While cleaning, the AI is also actively highlighting important details. It looks for dates ("Next Friday") and specific people ("Vedant") and tags them for later use.', 16)
bullet(tf, 'Result: This greatly reduces the amount of text, making the final summary much faster to generate.', 16)

slide_footer(s, 8)

# --- Slide 9: BART
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '7. Step 5: Writing a Smart Summary (BART Transformer)')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12.0), Inches(5.5))
st(tf, 'We use a massive Deep Learning model (facebook/bart-large-cnn) to write the summary.', sz=18, color=NAVY, bold=True)

bullet(tf, 'Most basic AI summarizers use the "Extractive" method—they just copy the three most important sentences from the transcript and delete the rest. This feels very choppy.', 16)
bullet(tf, 'Our system uses the "Abstractive" method. The model actually reads the text, understands the overall theme, and then writes completely new, highly readable sentences on its own, just like a human secretary would.', 16)
bullet(tf, 'Handling Long Meetings: I wrote a custom algorithm that safely breaks up 2-hour long meetings into smaller chunks so the computer doesn\'t run out of memory.', 16)

slide_footer(s, 9)

# --- Slide 10: Action Engine
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '8. Step 6: Finding the Action Items')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12.0), Inches(5.5))
st(tf, 'We extract a table of tasks defining: Who, What, and When.', sz=18, color=NAVY, bold=True)

bullet(tf, 'Finding the Intent: We don\'t just look for words like "deadline". We use an AI model that understands logical intent. It can read a sentence and decide if it sounds like a task.', 16)
bullet(tf, 'Assigning the Task: If the manager says "Vedant, I need you to build the API", our system is smart enough to assign the task to "Vedant" rather than assigning it to the speaker.', 16)
bullet(tf, 'Deduplication: It also groups duplicates! It knows that "by Friday" and "by Friday Evening" belong to the same task, keeping the final dashboard very clean.', 16)
bullet(tf, 'Estimating Priority: Using keyword scanning, it labels tasks automatically as High, Medium, or Low priority.', 16)

slide_footer(s, 10)

# --- Slide 11: UI
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '9. The Dashboard Interface (Streamlit)')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12.0), Inches(5.5))
st(tf, 'A beautiful frontend application built to present our complex backend.', sz=18, color=NAVY, bold=True)

bullet(tf, 'We built a sleek, Python-native Web Application using Streamlit.', 16)
bullet(tf, 'Modern Aesthetics: We applied custom "Glassmorphism" CSS stylesheets. This means the user interface has a very premium, translucent, dark-mode look that feels highly professional.', 16)
bullet(tf, 'Data Visualizations: Our dashboard includes automated charts (like a Donut Chart) that immediately show you how many "High Priority" tasks are pending, or who has the most tasks assigned to them.', 13)
bullet(tf, 'JSON Export: Users can easily export all these summaries and tasks as a file.', 13)

if os.path.exists(UI_SCREENSHOT):
    s.shapes.add_picture(UI_SCREENSHOT, Inches(6.8), Inches(1.5), Inches(6.0))
else:
    rect(s, Inches(6.8), Inches(1.5), Inches(6.0), Inches(5.0), LGRAY)
    tf2 = tb(s, Inches(6.8), Inches(3.5), Inches(6.0), Inches(1))
    st(tf2, "[ UI Screenshot Data ]", sz=18, color=MGRAY, align=PP_ALIGN.CENTER)


slide_footer(s, 11)

# --- Slide 12: Challenges
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '10. Challenges We Overcame During Development')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12.0), Inches(5.5))

ap(tf, 'Challenge 1: Dealing with Audio Formats', sz=18, color=RED, bold=True)
bullet(tf, 'The problem was that Python crashed when trying to read normal MP3 files because Windows lacks native decoders.', 15)
bullet(tf, 'We solved this by integrating a tool called FFmpeg directly into the OS environment path to force audio conversions safely in the background.', 15)

ap(tf, '', sz=4)
ap(tf, 'Challenge 2: Managing Computer Memory', sz=18, color=RED, bold=True)
bullet(tf, 'Running three massive AI models simultaneously will crash an average laptop due to running out of GPU VRAM.', 15)
bullet(tf, 'We solved this by writing strict memory management code that turns models off and clears them from memory the moment their specific job is done.', 15)

slide_footer(s, 12)

# --- Slide 13: Conclusion
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, WHITE); title_bar(s, '11. Conclusion & Future Scope')

tf = tb(s, Inches(0.6), Inches(1.4), Inches(12), Inches(5.5))
st(tf, 'Final Thoughts:', sz=18, color=DBLUE, bold=True)
bullet(tf, 'We proved that we can successfully transition away from simple "audio recording" towards software that actually "listens and understands" humans.', 16)
bullet(tf, 'By combining speaker detection with transcription, we create a foolproof system for corporate accountability.', 16)

ap(tf, '', sz=6)
ap(tf, 'Future Scope for the Project:', sz=18, color=DBLUE, bold=True, sp=Pt(4))
bullet(tf, 'Direct App Integration: We plan to update the software so that extracted tasks can be pushed automatically to apps like Jira, Trello, or Slack.', 16)
bullet(tf, 'Real-Time Microphone Feeds: Instead of uploading saved audio files, we eventually want the dashboard to process live audio streams during the actual meeting.', 16)

slide_footer(s, 13)

# --- Slide 14: Thank You
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s, NAVY); rect(s, Inches(0), Inches(0), Inches(13.333), Pt(5), GOLD); rect(s, Inches(0), Inches(7.3), Inches(13.333), Inches(0.2), DBLUE)

if os.path.exists(LOGO):
    s.shapes.add_picture(LOGO, Inches(5.4), Inches(0.5), Inches(2.6))

tf = tb(s, Inches(2), Inches(2.8), Inches(9.3), Inches(1.0))
st(tf, 'Thank You', sz=48, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
rect(s, Inches(5.5), Inches(3.8), Inches(2.5), Pt(3), GOLD)
tf = tb(s, Inches(2), Inches(4.2), Inches(9.3), Inches(0.6))
st(tf, 'Open for Questions Mode', sz=22, color=RGBColor(0x90, 0xCA, 0xF9), align=PP_ALIGN.CENTER)

# Save output
prs.save(OUTPUT_PPT)
print(f'PPT saved: {OUTPUT_PPT}')
