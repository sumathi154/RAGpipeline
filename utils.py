import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load model once and cache it for the project
_model = SentenceTransformer('all-MiniLM-L6-v2')

def get_embeddings(text_list):
    """Converts a list of strings into numerical vectors."""
    return _model.encode(text_list)

def create_chunks(text, chunk_size=200, overlap=50):
    """Splits raw text into overlapping segments."""
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i : i + chunk_size]
        chunks.append(chunk)
        if i + chunk_size >= len(text):
            break
    return chunks

def build_faiss_index(embeddings):
    """Creates a FAISS index from embeddings."""
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    return index

def retrieve_context(query, index, chunks, k=1):
    """Finds the most relevant chunk for a user query."""
    query_vec = _model.encode([query]).astype('float32')
    distances, indices = index.search(query_vec, k)
    relevant_chunks = [chunks[i] for i in indices[0]]
    return " ".join(relevant_chunks)