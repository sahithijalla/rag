import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

# Load embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Paths
VECTOR_DIR = "vectorstore"
DOCS_DIR = "docs"
FAISS_INDEX = os.path.join(VECTOR_DIR, "faiss_index.bin")
MAPPING_FILE = os.path.join(VECTOR_DIR, "mapping.pkl")

def load_pdfs():
    texts = []
    for file in os.listdir(DOCS_DIR):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(DOCS_DIR, file))
            for page in reader.pages:
                texts.append(page.extract_text())
    return texts

def chunk_text(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

def build_vectorstore():
    os.makedirs(VECTOR_DIR, exist_ok=True)
    texts = load_pdfs()
    chunks = []
    for txt in texts:
        chunks.extend(chunk_text(txt))

    embeddings = embedder.encode(chunks, convert_to_numpy=True)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    
    with open(MAPPING_FILE, "wb") as f:
        pickle.dump(chunks, f)

    faiss.write_index(index, FAISS_INDEX)

def retrieve(query, top_k=3):
    if not os.path.exists(FAISS_INDEX):
        return ["No vectorstore found. Please upload a PDF first."]
    
    index = faiss.read_index(FAISS_INDEX)
    with open(MAPPING_FILE, "rb") as f:
        chunks = pickle.load(f)

    query_vec = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vec, top_k)

    return [chunks[i] for i in indices[0]]
