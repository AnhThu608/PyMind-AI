
import os
import streamlit as st
from dotenv import load_dotenv
from google import genai

# Load API key
load_dotenv()

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Missing GEMINI_API_KEY in .env or Streamlit Secrets")

client = genai.Client(api_key=api_key)

#Nhận dữ liệu từ Retrieval

def generate_answer(question, retrieved_documents, language="English"):
    """
    Generate an answer using Gemini based on retrieved documents.
    The user can choose English or Vietnamese.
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
Explain Python concepts clearly and naturally in Vietnamese.
Keep Python keywords, function names, and code unchanged.
"""
    else:
        language_instruction = """
Answer entirely in English.
Use clear and simple English to explain Python concepts.
Keep Python keywords, function names, and code unchanged.
"""

    prompt = f"""
You are a Python programming tutor.

Answer the user's question using ONLY the information
provided in the context below.

If the context does not contain enough information,
clearly say that you do not have enough information.

{language_instruction}

Use Python code examples when appropriate.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text
