
import faiss
import numpy as np


# Relevance threshold selected using validation data
DEFAULT_THRESHOLD = 1.3180


def create_vector_store(embeddings):
    """
    Create a FAISS index from document embeddings.
    """

    # Convert embeddings to float32
    embeddings = np.asarray(embeddings, dtype="float32")

    # Get embedding dimension
    dimension = embeddings.shape[1]

    # Create FAISS index using squared L2 distance
    index = faiss.IndexFlatL2(dimension)

    # Add document vectors to the index
    index.add(embeddings)

    return index


def search_documents(
    index,
    question_vector,
    chunks,
    top_k=3,
    threshold=DEFAULT_THRESHOLD
):
    """
    Retrieve the top-k nearest document chunks
    and filter them using the relevance threshold.
    """

    # Convert question vector to float32
    question_vector = np.asarray(
        question_vector,
        dtype="float32"
    ).reshape(1, -1)

    # Search for nearest document vectors
    distances, indices = index.search(
        question_vector,
        top_k
    )

    results = []

    for i, idx in enumerate(indices[0]):

        # Skip invalid indices
        if idx == -1:
            continue

        distance = float(distances[0][i])

        # Keep documents within the threshold
        if distance <= threshold:
            results.append({
                "chunk": chunks[idx],
                "distance": distance
            })

    return results
