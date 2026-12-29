
import streamlit as st

st.set_page_config(
    page_title="PyMind AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

import streamlit as st
from data_loader import load_documents, create_chunks
from embedding import create_embeddings, embed_question
from vector_store import create_vector_store, search_documents
from generation import generate_answer


# ==========================================
# 1. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #f5faf3 0%, #edf7ee 100%);
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #e5f4e6 0%, #f3faf1 100%);
    border-right: 1px solid #d4e9d5;
}

section[data-testid="stSidebar"] h1 {
    color: #175b35;
}

/* Headings */
h1, h2, h3 {
    color: #174c30;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #238348, #126437);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.55rem 1rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #36a45e, #197844);
    color: white;
    border: none;
    transform: translateY(-2px);
}

/* Chat input */
.stChatInput textarea {
    background-color: white;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background-color: rgba(255,255,255,0.82);
    border: 1px solid #e0eee0;
    border-radius: 18px;
    padding: 15px;
    margin-bottom: 12px;
}

/* Custom cards */
.topic-card {
    background: white;
    border: 1px solid #dcebdd;
    border-radius: 16px;
    padding: 18px;
    min-height: 125px;
    transition: 0.2s ease;
}

.topic-card:hover {
    border-color: #79bd85;
    box-shadow: 0 5px 18px rgba(35, 110, 60, 0.10);
    transform: translateY(-3px);
}

.topic-icon {
    font-size: 28px;
}

.topic-title {
    color: #205c37;
    font-size: 17px;
    font-weight: 700;
    margin-top: 8px;
}

.topic-desc {
    color: #718675;
    font-size: 13px;
    margin-top: 5px;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #174c32, #287d4b);
    border-radius: 22px;
    padding: 30px;
    color: white;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    font-size: 35px;
    margin-bottom: 8px;
}

.hero p {
    color: #d9f0dd;
    font-size: 16px;
}

/* Status */
.status {
    display: inline-block;
    background: #dff5e4;
    color: #247342;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

/* Footer */
.footer {
    text-align: center;
    color: #829786;
    font-size: 12px;
    padding: 25px 0 5px 0;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. LOAD RAG SYSTEM
# ==========================================

@st.cache_resource(show_spinner=False)
def initialize_system():

    documents = load_documents()

    chunks = create_chunks(documents)

    embeddings = create_embeddings(chunks)

    index = create_vector_store(embeddings)

    return documents, chunks, index


# ==========================================
# 3. INITIALIZE SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "page" not in st.session_state:
    st.session_state.page = "Chat with AI"


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:15px 5px;">
        <div style="font-size:45px;">🐍</div>
        <h1 style="font-size:27px; margin:0;">
            PyMind AI 🌿
        </h1>
        <p style="color:#63836b; font-size:13px;">
            Python Knowledge Assistant
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 🧭 Navigation")
    st.divider()

    st.markdown("### 🌐 Answer Language")

    answer_language = st.selectbox(
        "Choose response language",
        options=["English", "Vietnamese"],
        format_func=lambda x: (
            "🇬🇧 English" if x == "English"
            else "🇻🇳 Tiếng Việt"
        ),
        key="answer_language"
    )

    page = st.radio(
        "Choose a page",
        [
            "Chat with AI",
            "About the System",
            "Evaluation Results"
        ],
        label_visibility="collapsed",
        key="page"
    )

    st.divider()

    st.markdown("### 📚 Knowledge Topics")

    topics = [
        ("🐍", "Python Basics"),
        ("🔀", "Control Flow"),
        ("🧱", "Data Structures"),
        ("⚙️", "Functions"),
        ("🧩", "Object-Oriented Programming")
    ]

    for icon, topic in topics:
        st.markdown(
            f"""
            <div style="
                background:#e2f2e3;
                padding:10px 12px;
                border-radius:10px;
                margin-bottom:8px;
                color:#28633b;
                font-weight:600;
                font-size:14px;">
                {icon} &nbsp; {topic}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("""
    <div style="
        background:#d9efdc;
        padding:14px;
        border-radius:14px;
        margin-top:20px;">
        <b style="color:#205b35;">🌱 Learning tip</b>
        <p style="font-size:12px; color:#58745e;">
        Ask specific questions to get more relevant
        explanations from the Python knowledge base.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 5. CHAT PAGE
# ==========================================

if page == "Chat with AI":

    st.markdown("""
    <div class="hero">
        <div style="font-size:13px; font-weight:700;
                    letter-spacing:2px; color:#b9e9c5;">
            🌿 AI POWERED LEARNING
        </div>
        <h1>Let's explore Python!</h1>
        <p>
            Your personal Python assistant.
            Ask questions and learn programming step by step.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Load data and initialize FAISS
    try:
        with st.spinner("🌱 Preparing your Python knowledge base..."):
            documents, chunks, index = initialize_system()

        st.markdown(
            f"""
            <div class="status">
                ● SYSTEM READY &nbsp; | &nbsp;
                {len(documents)} DOCUMENTS &nbsp; | &nbsp;
                {len(chunks)} CHUNKS
            </div>
            """,
            unsafe_allow_html=True
        )

    except Exception as e:
        st.error(f"Unable to initialize the RAG system: {e}")
        st.stop()

    st.write("")

    # Welcome area
    if not st.session_state.messages:

        st.markdown("### 👋 Welcome to PyMind AI!")

        st.write(
            "I'm here to help you understand Python concepts "
            "using information from the knowledge base."
        )

        st.markdown("#### ✨ What would you like to learn?")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div class="topic-card">
                <div class="topic-icon">🐍</div>
                <div class="topic-title">Python Basics</div>
                <div class="topic-desc">
                    Variables, data types and operators.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="topic-card">
                <div class="topic-icon">🔀</div>
                <div class="topic-title">Control Flow</div>
                <div class="topic-desc">
                    Conditions, loops and decisions.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class="topic-card">
                <div class="topic-icon">🧱</div>
                <div class="topic-title">Data Structures</div>
                <div class="topic-desc">
                    Lists, tuples and dictionaries.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        col4, col5 = st.columns(2)

        with col4:
            st.markdown("""
            <div class="topic-card">
                <div class="topic-icon">⚙️</div>
                <div class="topic-title">Functions</div>
                <div class="topic-desc">
                    Reusable blocks of Python code.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col5:
            st.markdown("""
            <div class="topic-card">
                <div class="topic-icon">🧩</div>
                <div class="topic-title">Object-Oriented Programming</div>
                <div class="topic-desc">
                    Classes, objects and inheritance.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        st.info(
            "💡 Example: What is the difference between a list and a tuple?"
        )

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(
            message["role"],
            avatar="🌿" if message["role"] == "assistant" else "👤"
        ):

            st.markdown(message["content"])

            # Display retrieved sources
            if message["role"] == "assistant" and message.get("sources"):

                with st.expander(
                    f"📚 Retrieved Sources ({len(message['sources'])})"
                ):

                    for source in message["sources"]:

                        st.markdown(
                            f"**📄 {source['source']}**"
                        )

                        st.caption(
                            f"FAISS distance: {source['distance']:.4f}"
                        )

    # Chat input
    question = st.chat_input(
        "Ask your Python question here... 🌱"
    )

    if question:

        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        # Retrieve and generate
        with st.spinner("🌿 PyMind AI is thinking..."):

            try:
                question_vector = embed_question(question)

                retrieved_documents = search_documents(
                    index,
                    question_vector,
                    chunks
                )

                if not retrieved_documents:

                    if answer_language == "Vietnamese":
                        answer = (
                            "Xin lỗi, mình chưa có đủ thông tin "
                            "trong cơ sở dữ liệu Python hiện tại "
                            "để trả lời câu hỏi này. 🌱"
                        )
                    else:
                        answer = (
                            "I do not have enough information to answer "
                            "this question based on my current Python "
                            "knowledge base. 🌱"
                        )

                else:
                    answer = generate_answer(
                    question,
                    retrieved_documents,
                    language=answer_language
                )

                sources = [
                    {
                        "source": result["chunk"]["source"],
                        "distance": result["distance"]
                    }
                    for result in retrieved_documents
                ]

            except Exception as e:

                answer = (
                    "Sorry, an error occurred while processing "
                    "your question. Please try again."
                )

                sources = []

                st.error(f"Error details: {e}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })

        st.rerun()


# ==========================================
# 6. ABOUT PAGE
# ==========================================

elif page == "About the System":

    st.markdown("""
    <div class="hero">
        <h1>About PyMind AI 🌿</h1>
        <p>
            A Python programming question-answering system
            powered by Retrieval-Augmented Generation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🎯 Project Overview")

    st.write("""
    PyMind AI is designed to answer questions about Python
    programming based on a predefined knowledge base.

    The system combines semantic search and a generative AI model
    to retrieve relevant information and generate answers.
    """)

    st.markdown("### ⚙️ RAG Architecture")

    steps = [
        ("1. Document Loading", "Read Python learning materials."),
        ("2. Text Chunking", "Split documents into smaller sections."),
        ("3. Embedding", "Convert text into numerical vectors."),
        ("4. Vector Storage", "Store vectors using FAISS."),
        ("5. Retrieval", "Find the most relevant document chunks."),
        ("6. Generation", "Use Gemini to generate an answer.")
    ]

    for title, description in steps:

        st.markdown(
            f"""
            <div class="topic-card" style="min-height:auto; margin-bottom:10px;">
                <b style="color:#24633a;">{title}</b>
                <div style="color:#6c826f; font-size:14px;">
                    {description}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### 🛠️ Technologies")

    st.markdown("""
    - **Python** – Main programming language
    - **Streamlit** – User interface
    - **Sentence Transformers** – Text embeddings
    - **FAISS** – Vector similarity search
    - **Google Gemini** – Answer generation
    """)


# ==========================================
# 7. EVALUATION RESULTS PAGE
# ==========================================

elif page == "Evaluation Results":

    st.markdown("""
    <div class="hero">
        <h1>Evaluation Results 📊</h1>
        <p>
            Performance of the retrieval threshold
            on the independent test set.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Best Threshold")

    st.metric(
        "Selected threshold",
        "1.3180"
    )

    st.markdown("### Test Set Performance")

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    col1.metric("Precision", "93.75%")
    col2.metric("Recall", "100%")
    col3.metric("F1-score", "96.77%")
    col4.metric("Accuracy", "96.67%")

    st.markdown("### Confusion Matrix")

    st.table({
        "Prediction": ["In-scope", "Out-of-scope"],
        "Actual In-scope": [15, 0],
        "Actual Out-of-scope": [1, 14]
    })

    st.caption(
        "Evaluation based on 30 test questions: "
        "15 In-scope and 15 Out-of-scope."
    )


# ==========================================
# 8. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    🌿 PyMind AI — Python Knowledge Assistant
    <br>
    Powered by RAG · FAISS · Gemini
</div>
""", unsafe_allow_html=True)
