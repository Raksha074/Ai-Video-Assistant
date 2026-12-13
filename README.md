# ✨ AI Video Assistant

An AI-powered video intelligence app that turns long YouTube videos, podcasts, and meetings into structured summaries, actionable insights, searchable transcripts, and an interactive RAG-powered Q&A chat.

🔗 **Live Demo:** [Open AI Video Assistant](https://your-app-name.streamlit.app)

---

## 🚀 Key Features

- **Fast YouTube Transcript Fetching:** Retrieves transcripts reliably via the Supadata API without IP-blocking issues on cloud deployments.
- **Structured Summarisation:** Generates clean, scannable summaries of long-form videos using Groq LLMs.
- **Parallel Insight Extraction:** Uses Python's `ThreadPoolExecutor` to extract the video title, action items, key decisions, and open questions concurrently while building the vector store.
- **Interactive RAG Chat:** Ask follow-up questions grounded strictly in the video transcript, powered by LangChain, ChromaDB, and Sentence-Transformers.
- **Search & Export:** Search keywords inside the full transcript, preview videos directly in the sidebar, and download summaries (`.md`) or transcripts (`.txt`).
- **Rate-Limit Resilience:** Built-in retry handling and summary-based extraction to handle long transcripts smoothly without hitting token limits.

---

## 🛠️ Tech Stack

- **Frontend / UI:** Streamlit (Custom light-theme SaaS UI)
- **LLM Inference:** Groq API (`langchain-groq`)
- **Transcript Extraction:** Supadata API (YouTube) & `pydub` (Local audio fallback)
- **RAG Pipeline:** LangChain, ChromaDB, HuggingFace `sentence-transformers`
- **Concurrency:** Python `concurrent.futures.ThreadPoolExecutor`

---

## 📂 Project Structure

```text
Ai-Video-Assistant/
├── .streamlit/
│   └── config.toml           # Light theme & UI configuration
├── core/
│   ├── transcriber.py        # Audio transcription logic
│   ├── summarizer.py         # Summary & title generation (Groq)
│   ├── extractor.py          # Action items, decisions & questions extraction
│   └── rag_engine.py         # ChromaDB vector store & RAG Q&A chain
├── utils/
│   ├── youtube_transcript.py # Supadata API integration
│   └── audio_processor.py    # Local audio/video chunking
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
└── .gitignore

⚙️ Local Setup:

1. Clone the repository
Bash:
git clone [https://github.com/Raksha074/Ai-Video-Assistant.git](https://github.com/Raksha074/Ai-Video-Assistant.git)
cd Ai-Video-Assistant

2. Create a virtual environment & install dependencies
Bash:
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt


3. Configure environment variables
Create a .env file in the root directory:

Code snippet:
GROQ_API_KEY=your_groq_api_key
SUPADATA_API_KEY=your_supadata_api_key

4. Run the app
Bash
streamlit run app.py

☁️ Deployment (Streamlit Community Cloud)
Push the repository to GitHub.

Connect the repo on share.streamlit.io with app.py as the main file.


👤 Author
Raksha Narware

GitHub: @Raksha074
