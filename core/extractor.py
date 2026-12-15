import os
import time
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.2,
    )


def build_chain(system_prompt: str, language: str = "English"):
    llm = get_llm()
    full_prompt = (
        f"{system_prompt}\n\n"
        f"CRITICAL: Write the entire output strictly in {language}, "
        f"even if the transcript is in Hindi or another language. Translate everything into {language}."
    )
    return (
        ChatPromptTemplate.from_messages(
            [
                ("system", full_prompt),
                ("human", "{text}"),
            ]
        )
        | llm
        | StrOutputParser()
    )


def invoke_with_retry(chain, text: str, retries: int = 4) -> str:
    for attempt in range(retries):
        try:
            return chain.invoke({"text": text[:18000]})
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait = 5 * (attempt + 1)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Gemini rate limit exceeded after multiple retries.")


def extract_action_items(transcript: str, language: str = "English") -> str:
    chain = build_chain(
        "You are an expert analyst. From the transcript, "
        "extract all action items. For each provide:\n"
        "- Task description\n"
        "- Owner (who is responsible)\n"
        "- Deadline (if mentioned, else write 'Not specified')\n\n"
        "Format as a numbered list. If none found say 'No action items found.'",
        language=language,
    )
    return invoke_with_retry(chain, transcript)


def extract_key_decisions(transcript: str, language: str = "English") -> str:
    chain = build_chain(
        "You are an expert analyst. From the transcript, "
        "extract all key decisions made. Format as a numbered list. "
        "If none found say 'No key decisions found.'",
        language=language,
    )
    return invoke_with_retry(chain, transcript)


def extract_questions(transcript: str, language: str = "English") -> str:
    chain = build_chain(
        "From the transcript, extract all unresolved questions "
        "or topics needing follow-up. Format as a numbered list. "
        "If none found say 'No open questions found.'",
        language=language,
    )
    return invoke_with_retry(chain, transcript)