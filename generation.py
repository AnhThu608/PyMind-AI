
import os
import streamlit as st
from dotenv import load_dotenv
from google import genai

# Load API key from Streamlit Secrets or local .env
load_dotenv()

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "Missing GEMINI_API_KEY in .env or Streamlit Secrets"
    )

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"


def translate_question_to_english(question):
    """
    Convert a question into English for retrieval
    from the English Python knowledge base.

    If the question is already in English,
    return it unchanged.
    """

    prompt = f"""
Convert the following question into clear, concise English
for searching an English-language Python programming
knowledge base.

If the question is already in English, return it unchanged.

Preserve Python technical terms, identifiers,
keywords, and function names.

Return ONLY the converted question.
Do not answer the question.

Question:
{question}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    translated = (response.text or "").strip()

    if not translated:
        return question

    return translated


def generate_answer(
    question,
    retrieved_documents,
    language="English"
):
    """
    Generate an answer using Gemini based only
    on the retrieved document chunks.
    """

    context = ""

    for i, result in enumerate(retrieved_documents, 1):
        chunk = result["chunk"]

        context += f"\nDocument {i}:\n"
        context += chunk["text"] + "\n"
        context += f"Source: {chunk['source']}\n"

    if language == "Vietnamese":
        language_instruction = """
Answer entirely in Vietnamese.
Explain Python concepts clearly and naturally.
Keep Python keywords, identifiers, function names,
and code examples unchanged.
"""
    else:
        language_instruction = """
Answer entirely in English.
Use clear and simple English.
Keep Python keywords, identifiers, function names,
and code examples unchanged.
"""

    prompt = f"""
You are a Python programming tutor.

Answer the user's question using ONLY the information
provided in the context below.

Do not invent facts that are not supported by the context.

If the context does not contain enough information,
clearly say that there is not enough information
in the provided documents.

{language_instruction}

Use Python code examples when appropriate.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    answer = (response.text or "").strip()

    if not answer:
        return (
            "I could not generate an answer. Please try again."
        )

    return answer
