
from sentence_transformers import SentenceTransformer #sd mô hình tạo embedding
import numpy as np

# Load multilingual embedding model
model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2" #mô hình hỗ trợ nhiều ngôn ngữ, có V-A
)


def create_embeddings(chunks): #tạo vector cho các chunks tài liệu
    """
    Convert document chunks into numerical vectors.
    """

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode( #chuyển văn bản thành vector số
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True #chuẩn hóa vector
    )

    return np.asarray(embeddings, dtype="float32")


def embed_question(question): #tạo vector cho câu hỏi người dùng
    """
    Convert a user question into a numerical vector.
    """

    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(embedding, dtype="float32")
