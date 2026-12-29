
import textwrap
import streamlit as st

st.set_page_config(
    page_title="PyMind AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

from data_loader import load_documents, create_chunks
from embedding import create_embeddings, embed_question
from vector_store import create_vector_store, search_documents
from generation import (
    generate_answer,
    translate_question_to_english
)


# ==========================================
# 1. HTML RENDER HELPER
# ==========================================

def render_html(content):
    """Render HTML without accidental Markdown code blocks."""
    st.markdown(
        textwrap.dedent(content).strip(),
        unsafe_allow_html=True
    )


# ==========================================
# 2. CUSTOM CSS
# ==========================================

render_html("""
<style>
.stApp {
    background: linear-gradient(135deg, #f5faf3 0%, #edf7ee 100%);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #e5f4e6 0%, #f3faf1 100%);
    border-right: 1px solid #d4e9d5;
}

section[data-testid="stSidebar"] h1,
h1, h2, h3 {
    color: #174c30;
}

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
    transform: translateY(-2px);
}

[data-testid="stChatMessage"] {
    background-color: rgba(255,255,255,0.88);
    border: 1px solid #e0eee0;
    border-radius: 18px;
    padding: 15px;
    margin-bottom: 12px;
}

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
    box-shadow: 0 5px 18px rgba(35,110,60,0.10);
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

.status {
    display: inline-block;
    background: #dff5e4;
    color: #247342;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #829786;
    font-size: 12px;
    padding: 25px 0 5px 0;
}
</style>
""")


# ==========================================
# 3. LOAD RAG SYSTEM
# ==========================================

@st.cache_resource(show_spinner=False)
def initialize_system():

    documents = load_documents()
    chunks = create_chunks(documents)
    embeddings = create_embeddings(chunks)
    index = create_vector_store(embeddings)

    return documents, chunks, index


# ==========================================
# 4. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    render_html("""
    <div style="text-align:center; padding:15px 5px;">
        <div style="font-size:45px;">🐍</div>
        <h1 style="font-size:27px; margin:0;">
            PyMind AI 🌿
        </h1>
        <p style="color:#63836b; font-size:13px;">
            Python Knowledge Assistant
        </p>
    </div>
    """)

    st.divider()

    st.markdown("### 🧭 Navigation")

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

        render_html(f"""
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
        """)

    st.divider()

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    render_html("""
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
    """)


# ==========================================
# 6. CHAT PAGE
# ==========================================

if page == "Chat with AI":

    render_html("""
    <div class="hero">
        <div style="
            font-size:13px;
            font-weight:700;
            letter-spacing:2px;
            color:#b9e9c5;">
            🌿 AI POWERED LEARNING
        </div>
        <h1>Let's explore Python!</h1>
        <p>
            Your personal Python assistant.
            Ask questions and learn programming step by step.
        </p>
    </div>
    """)

    # Initialize RAG system
    try:
        with st.spinner(
            "🌱 Preparing your Python knowledge base..."
        ):
            documents, chunks, index = initialize_system()

        render_html(f"""
        <div class="status">
            ● SYSTEM READY &nbsp; | &nbsp;
            {len(documents)} DOCUMENTS &nbsp; | &nbsp;
            {len(chunks)} CHUNKS
        </div>
        """)

    except Exception as e:
        st.error(f"Unable to initialize the RAG system: {e}")
        st.stop()

    st.write("")

    # Welcome page
    if not st.session_state.messages:

        st.markdown("### 👋 Welcome to PyMind AI!")

        st.write(
            "I'm here to help you understand Python concepts "
            "using information from the knowledge base."
        )

        st.markdown("#### ✨ What would you like to learn?")

        col1, col2, col3 = st.columns(3)

        with col1:
            render_html("""
            <div class="topic-card">
                <div class="topic-icon">🐍</div>
                <div class="topic-title">Python Basics</div>
                <div class="topic-desc">
                    Variables, data types and operators.
                </div>
            </div>
            """)

        with col2:
            render_html("""
            <div class="topic-card">
                <div class="topic-icon">🔀</div>
                <div class="topic-title">Control Flow</div>
                <div class="topic-desc">
                    Conditions, loops and decisions.
                </div>
            </div>
            """)

        with col3:
            render_html("""
            <div class="topic-card">
                <div class="topic-icon">🧱</div>
                <div class="topic-title">Data Structures</div>
                <div class="topic-desc">
                    Lists, tuples and dictionaries.
                </div>
            </div>
            """)

        st.write("")

        col4, col5 = st.columns(2)

        with col4:
            render_html("""
            <div class="topic-card">
                <div class="topic-icon">⚙️</div>
                <div class="topic-title">Functions</div>
                <div class="topic-desc">
                    Reusable blocks of Python code.
                </div>
            </div>
            """)

        with col5:
            render_html("""
            <div class="topic-card">
                <div class="topic-icon">🧩</div>
                <div class="topic-title">
                    Object-Oriented Programming
                </div>
                <div class="topic-desc">
                    Classes, objects and inheritance.
                </div>
            </div>
            """)

        st.write("")

        st.info(
            "💡 Example: What is the difference between a list and a tuple?"
        )

    # Display conversation history
    for message in st.session_state.messages:

        with st.chat_message(
            message["role"],
            avatar=(
                "🌿" if message["role"] == "assistant"
                else "👤"
            )
        ):

            st.markdown(message["content"])

            if (
                message["role"] == "assistant"
                and message.get("sources")
            ):

                with st.expander(
                    f"📚 Retrieved Sources ({len(message['sources'])})"
                ):

                    for source in message["sources"]:

                        st.markdown(f"**📄 {source['source']}**")

                        st.caption(
                            f"FAISS distance: "
                            f"{source['distance']:.4f}"
                        )

    # Chat input
    question = st.chat_input(
        "Ask your Python question here... 🌱"
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.spinner("🌿 PyMind AI is thinking..."):

            try:

                # Step 1: Translate question for retrieval
                retrieval_question = (
                    translate_question_to_english(question)
                )

                # Step 2: Create question embedding
                question_vector = embed_question(
                    retrieval_question
                )

                # Step 3: Retrieve relevant chunks
                retrieved_documents = search_documents(
                    index,
                    question_vector,
                    chunks
                )

                # Step 4: Generate answer
                if not retrieved_documents:

                    if answer_language == "Vietnamese":
                        answer = (
                            "Xin lỗi, mình chưa có đủ thông tin "
                            "trong cơ sở dữ liệu Python hiện tại "
                            "để trả lời câu hỏi này. 🌱"
                        )
                    else:
                        answer = (
                            "I do not have enough information "
                            "to answer this question based on "
                            "my current Python knowledge base. 🌱"
                        )

                else:

                    answer = generate_answer(
                        question,
                        retrieved_documents,
                        language=answer_language
                    )

                # Step 5: Save retrieved sources
                sources = [
                    {
                        "source": result["chunk"]["source"],
                        "distance": result["distance"]
                    }
                    for result in retrieved_documents
                ]

            except Exception as e:

                if answer_language == "Vietnamese":
                    answer = (
                        "Xin lỗi, đã xảy ra lỗi khi xử lý câu hỏi. "
                        "Em hãy thử lại nhé."
                    )
                else:
                    answer = (
                        "Sorry, an error occurred while "
                        "processing your question. Please try again."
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
# 7. ABOUT PAGE
# ==========================================

elif page == "About the System":

    render_html("""
    <div class="hero">
        <h1>About PyMind AI 🌿</h1>
        <p>
            A Python programming question-answering system
            powered by Retrieval-Augmented Generation.
        </p>
    </div>
    """)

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

        render_html(f"""
        <div class="topic-card"
             style="min-height:auto; margin-bottom:10px;">
            <b style="color:#24633a;">{title}</b>
            <div style="color:#6c826f; font-size:14px;">
                {description}
            </div>
        </div>
        """)

    st.markdown("### 🛠️ Technologies")

    st.markdown("""
    - **Python** – Main programming language
    - **Streamlit** – User interface
    - **Sentence Transformers** – Text embeddings
    - **FAISS** – Vector similarity search
    - **Google Gemini** – Answer generation
    """)


# ==========================================
# 8. EVALUATION RESULTS PAGE
# ==========================================

elif page == "Evaluation Results":

    render_html("""
    <div class="hero">
        <h1>Evaluation Results 📊</h1>
        <p>
            Performance of the retrieval threshold
            on the independent test set.
        </p>
    </div>
    """)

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
# 9. FOOTER
# ==========================================

render_html("""
<div class="footer">
    🌿 PyMind AI — Python Knowledge Assistant
    <br>
    Powered by RAG · FAISS · Gemini
</div>
""")
