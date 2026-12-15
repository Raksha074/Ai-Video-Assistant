from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
import os


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.3,
    )


def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200,
    )
    return splitter.split_text(transcript)


def summarize(transcript: str, language: str = "English") -> str:
    llm = get_llm()

    map_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Summarize this portion of a transcript concisely. "
                "CRITICAL: Write strictly in {language}, even if the transcript is in Hindi or another language.",
            ),
            ("human", "{text}"),
        ]
    )

    map_chain = map_prompt | llm | StrOutputParser()
    chunks = split_transcript(transcript)

    chunk_summaries = [
        map_chain.invoke({"text": chunk, "language": language}) for chunk in chunks
    ]
    combined = "\n\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert summarizer. Combine these partial summaries "
                "into one final professional summary in bullet points. "
                "CRITICAL: The entire output MUST be strictly in {language}. Translate everything into {language}.",
            ),
            ("human", "{text}"),
        ]
    )

    combined_chain = combined_prompt | llm | StrOutputParser()
    return combined_chain.invoke({"text": combined, "language": language})


def generate_title(transcript: str, language: str = "English") -> str:
    llm = get_llm()

    title_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Based on the transcript, generate a short professional title (max 8 words). "
                "CRITICAL: Write the title strictly in {language}. Only return the title, nothing else.",
            ),
            ("human", "{text}"),
        ]
    )

    title_chain = title_prompt | llm | StrOutputParser()
    return title_chain.invoke({"text": transcript[:2000], "language": language})