from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from utils.audio_processor import process_input
from utils.youtube_transcript import is_youtube_url, fetch_youtube_transcript
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()


def run_pipeline(source: str, language: str = "english") -> dict:
    print("Starting AI Video Assistant...")

    if is_youtube_url(source):
        print("Detected YouTube URL. Fetching transcript directly...")
        transcript = fetch_youtube_transcript(source)
    else:
        print("Detected local file. Processing audio...")
        chunks = process_input(source)
        transcript = transcribe_all(chunks, language)

    with open("transcript.txt", "w", encoding="utf-8") as f:
        f.write(transcript)
    print(f"Transcript ready ({len(transcript)} characters)")

    # Summary aur RAG vector store ek saath start honge
    with ThreadPoolExecutor(max_workers=5) as executor:
        f_rag = executor.submit(build_rag_chain, transcript)
        summary = summarize(transcript)

        # Summary aate hi baaki 4 calls ek saath parallel chalengi
        f_title = executor.submit(generate_title, summary)
        f_actions = executor.submit(extract_action_items, summary)
        f_decisions = executor.submit(extract_key_decisions, summary)
        f_questions = executor.submit(extract_questions, summary)

        title = f_title.result()
        action_item = f_actions.result()
        decisions = f_decisions.result()
        questions = f_questions.result()
        rag_chain = f_rag.result()

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_item,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


if __name__ == "__main__":
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish): ").strip() or "english"
    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"📌 Title: {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print("=" * 60)

    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")