import os
import tempfile
import streamlit as st
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from utils.audio_processor import process_input
from utils.youtube_transcript import is_youtube_url, fetch_youtube_transcript
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Bright Modern SaaS CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg: #f8fafc;
    --surface: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --primary: #4f46e5;
    --primary-hover: #4338ca;
    --accent: #0ea5e9;
    --soft-indigo: #eef2ff;
    --soft-cyan: #ecfeff;
    --soft-emerald: #ecfdf5;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: var(--text) !important;
}

.stApp {
    background:
        radial-gradient(circle at 15% 0%, rgba(99, 102, 241, 0.10), transparent 38%),
        radial-gradient(circle at 85% 5%, rgba(14, 165, 233, 0.10), transparent 35%),
        var(--bg) !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid var(--border) !important;
}

/* Hero Banner */
.hero-box {
    background: linear-gradient(135deg, #ffffff 0%, #eef2ff 55%, #ecfeff 100%);
    border: 1px solid #dbeafe;
    border-radius: 18px;
    padding: 2rem 2.25rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 8px 30px rgba(79, 70, 229, 0.06);
}

.hero-badge {
    display: inline-block;
    background: var(--soft-indigo);
    color: var(--primary);
    border: 1px solid #c7d2fe;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    margin-bottom: 0.75rem;
}

.hero-title {
    font-size: clamp(1.9rem, 4vw, 2.8rem);
    font-weight: 800;
    line-height: 1.15;
    margin: 0;
    background: linear-gradient(135deg, #0f172a 0%, #4f46e5 60%, #0ea5e9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    color: var(--muted);
    font-size: 0.98rem;
    margin-top: 0.5rem;
}

/* Feature Cards (Empty State) */
.feature-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.35rem;
    height: 100%;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.feature-card:hover {
    transform: translateY(-3px);
    border-color: #a5b4fc;
    box-shadow: 0 10px 25px rgba(79, 70, 229, 0.10);
}
.feature-icon {
    font-size: 1.6rem;
    margin-bottom: 0.5rem;
}
.feature-title {
    font-weight: 700;
    font-size: 1rem;
    color: var(--text);
    margin-bottom: 0.3rem;
}
.feature-desc {
    font-size: 0.86rem;
    color: var(--muted);
    line-height: 1.5;
}

/* Metric Cards */
.metric-pill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
}
.metric-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
}
.metric-value {
    font-size: 1.25rem;
    font-weight: 800;
    color: var(--text);
    margin-top: 0.15rem;
}

/* Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4f46e5, #6366f1) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.55rem 1.25rem !important;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.25) !important;
    transition: all 0.2s ease !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 10px 24px rgba(79, 70, 229, 0.35) !important;
}

.stButton > button[kind="secondary"] {
    background: #ffffff !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
.stButton > button[kind="secondary"]:hover {
    border-color: var(--primary) !important;
    color: var(--primary) !important;
    background: var(--soft-indigo) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: #ffffff;
    padding: 0.35rem;
    border-radius: 12px;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 600;
    color: var(--muted);
    padding: 0.5rem 1rem;
}
.stTabs [aria-selected="true"] {
    background: var(--soft-indigo) !important;
    color: var(--primary) !important;
}

/* Containers with border */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border-radius: 14px !important;
    border: 1px solid var(--border) !important;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.03) !important;
}

/* Inputs */
.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: #ffffff !important;
    border-radius: 10px !important;
    border: 1px solid #cbd5e1 !important;
    color: var(--text) !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.14) !important;
}
</style>
""", unsafe_allow_html=True)

# ─── Session State ──────────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "source_url": "",
    "input_mode": "YouTube URL",
    "pending_question": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def run_interactive_pipeline(source: str, language: str):
    """Fast Supadata + Parallel Gemini + RAG pipeline with live Streamlit status."""
    out_lang = (
        "Hinglish (conversational Hindi written in Roman/English script, not Devanagari)"
        if language.lower() == "hinglish"
        else "English"
    )

    with st.status("✨ Analyzing video...", expanded=True) as status:
        if is_youtube_url(source):
            st.write("📥 Fetching YouTube transcript...")
            transcript = fetch_youtube_transcript(source)
        else:
            st.write("🔊 Processing uploaded audio/video file...")
            chunks = process_input(source)
            st.write("📝 Transcribing audio...")
            transcript = transcribe_all(chunks, language)

        st.write(f"✅ Transcript ready ({len(transcript):,} characters)")
        st.write("📋 Generating summary & building RAG vector store in parallel...")

        with ThreadPoolExecutor(max_workers=2) as executor:
            f_rag = executor.submit(build_rag_chain, transcript)
            summary = summarize(transcript, out_lang)

            st.write("🔍 Extracting title, action items, decisions & open questions...")
            f_title = executor.submit(generate_title, summary, out_lang)
            f_actions = executor.submit(extract_action_items, summary, out_lang)
            f_decisions = executor.submit(extract_key_decisions, summary, out_lang)
            f_questions = executor.submit(extract_questions, summary, out_lang)

            title = f_title.result()
            action_items = f_actions.result()
            decisions = f_decisions.result()
            questions = f_questions.result()
            rag_chain = f_rag.result()

        status.update(label="✅ Analysis Complete!", state="complete", expanded=False)

    return {
        "source": source,
        "language": language,
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ✨ AI Video Assistant")
    st.caption("Turn long videos & meetings into structured notes & interactive Q&A.")
    st.divider()

    input_mode = st.radio(
        "Input Source",
        ["YouTube URL", "Upload File"],
        horizontal=True,
        index=0 if st.session_state.input_mode == "YouTube URL" else 1,
    )
    st.session_state.input_mode = input_mode

    source = ""
    uploaded_file = None

    if input_mode == "YouTube URL":
        source = st.text_input(
            "YouTube URL",
            value=st.session_state.source_url,
            placeholder="https://youtu.be/...",
        )
        st.session_state.source_url = source
    else:
        uploaded_file = st.file_uploader(
            "Upload Meeting Video or Audio",
            type=["mp4", "mp3", "wav", "m4a", "mkv", "webm"],
            help="Best performance with audio files or videos under 50 MB.",
        )

    language = st.selectbox("Output Language", ["english", "hinglish"], index=0)

    run_btn = st.button("⚡ Analyze Video", type="primary", use_container_width=True)

    if st.session_state.result:
        if st.button("🔄 New Video", type="secondary", use_container_width=True):
            st.session_state.result = None
            st.session_state.chat_history = []
            st.session_state.source_url = ""
            st.rerun()

    # Live Video Preview in Sidebar
    if input_mode == "YouTube URL" and source.strip() and is_youtube_url(source.strip()):
        st.divider()
        st.caption("🎬 Video Preview")
        st.video(source.strip())

# ─── Hero Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-box">
    <div class="hero-badge">⚡ GEMINI + RAG POWERED</div>
    <div class="hero-title">AI Video Assistant</div>
    <div class="hero-sub">Instant summaries, action items, searchable transcripts, and live Q&A chat for YouTube videos or meeting recordings.</div>
</div>
""", unsafe_allow_html=True)

# ─── Trigger Pipeline ───────────────────────────────────────────────────────────
if run_btn:
    if input_mode == "YouTube URL":
        if not source.strip():
            st.warning("Please enter a YouTube URL in the sidebar.")
        else:
            try:
                st.session_state.result = run_interactive_pipeline(source.strip(), language)
                st.session_state.chat_history = []
                st.rerun()
            except Exception as e:
                st.error(f"❌ Something went wrong: {e}")
    else:
        if uploaded_file is None:
            st.warning("Please upload a video or audio file in the sidebar.")
        else:
            tmp_path = None
            try:
                suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name

                st.session_state.result = run_interactive_pipeline(tmp_path, language)
                st.session_state.chat_history = []
                st.rerun()
            except Exception as e:
                st.error(f"❌ Something went wrong: {e}")
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

# ─── Results Dashboard ──────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result
    word_count = len(r["transcript"].split())
    read_mins = max(1, round(word_count / 200))

    # Title + Metrics Row
    st.subheader(f"📌 {r['title']}")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="metric-pill"><div class="metric-label">Words</div><div class="metric-value">{word_count:,}</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-pill"><div class="metric-label">Est. Read Time</div><div class="metric-value">{read_mins} min</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-pill"><div class="metric-label">Language</div><div class="metric-value">{r["language"].title()}</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown('<div class="metric-pill"><div class="metric-label">RAG Status</div><div class="metric-value" style="color:#059669">● Ready</div></div>', unsafe_allow_html=True)

    st.write("")

    # Interactive Tabs
    tab_summary, tab_insights, tab_transcript, tab_chat = st.tabs([
        "📋 Summary",
        "✅ Action & Insights",
        "📝 Transcript",
        "💬 Chat with Video",
    ])

    # 1. Summary Tab
    with tab_summary:
        with st.container(border=True):
            st.markdown(r["summary"])
        st.download_button(
            "⬇️ Download Summary (.md)",
            data=f"# {r['title']}\n\n{r['summary']}",
            file_name="video_summary.md",
            mime="text/markdown",
        )

    # 2. Insights Tab
    with tab_insights:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("#### ✅ Action Items")
                st.markdown(r["action_items"])
        with c2:
            with st.container(border=True):
                st.markdown("#### 🔑 Key Decisions")
                st.markdown(r["key_decisions"])

        with st.container(border=True):
            st.markdown("#### ❓ Open Questions & Follow-ups")
            st.markdown(r["open_questions"])

    # 3. Transcript Tab (Searchable + Downloadable)
    with tab_transcript:
        search_term = st.text_input("🔎 Search inside transcript", placeholder="Type a keyword to highlight or check...")
        text_to_show = r["transcript"]
        if search_term.strip():
            matches = text_to_show.lower().count(search_term.strip().lower())
            st.info(f"Found **{matches}** match(es) for `{search_term}`.")

        st.text_area("Full Transcript", value=text_to_show, height=380, label_visibility="collapsed")
        st.download_button(
            "⬇️ Download Transcript (.txt)",
            data=r["transcript"],
            file_name="transcript.txt",
            mime="text/plain",
        )

    # 4. Interactive RAG Chat Tab
    with tab_chat:
        st.caption("Ask anything about the video — answers are grounded directly in the transcript.")

        # Suggested quick-question chips
        st.markdown("**Quick Prompts:**")
        q_cols = st.columns(3)
        quick_prompts = [
            "Summarize the main message in 3 bullets",
            "What are the most important takeaways?",
            "Were any specific examples or stories shared?",
        ]
        for idx, qp in enumerate(quick_prompts):
            if q_cols[idx].button(f"💡 {qp}", key=f"qp_{idx}", use_container_width=True):
                st.session_state.pending_question = qp

        st.divider()

        # Render chat messages
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Handle chat input or clicked quick prompt
        typed_prompt = st.chat_input("Ask a question about this video...")
        active_prompt = typed_prompt or st.session_state.pending_question

        if active_prompt:
            st.session_state.pending_question = None
            st.session_state.chat_history.append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching transcript & generating answer..."):
                    answer = ask_question(r["rag_chain"], active_prompt)
                    st.markdown(answer)

            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat", type="secondary"):
                st.session_state.chat_history = []
                st.rerun()

# ─── Empty / Landing State ──────────────────────────────────────────────────────
else:
    st.markdown("### What you get in seconds")
    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📋</div>
            <div class="feature-title">Structured Summaries</div>
            <div class="feature-desc">Clean, scannable highlights from long podcasts, lectures, and meetings.</div>
        </div>
        """, unsafe_allow_html=True)
    with f2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">✅</div>
            <div class="feature-title">Actionable Insights</div>
            <div class="feature-desc">Automatically pulls out action items, key decisions, and open questions.</div>
        </div>
        """, unsafe_allow_html=True)
    with f3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">💬</div>
            <div class="feature-title">RAG-Powered Chat</div>
            <div class="feature-desc">Ask follow-up questions grounded strictly in the video's transcript.</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    with st.container(border=True):
        c_left, c_right = st.columns([3, 1], vertical_alignment="center")
        with c_left:
            st.markdown("**🚀 Want to test it right away?**")
            st.caption("Load a sample YouTube video into the sidebar with one click.")
        with c_right:
            if st.button("Try Sample Video", type="secondary", use_container_width=True):
                st.session_state.input_mode = "YouTube URL"
                st.session_state.source_url = "https://youtu.be/zVDhOWhZRbw"
                st.rerun()