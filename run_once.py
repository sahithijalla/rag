from rag_utils import build_vectorstore

if __name__ == "__main__":
    print("📂 Building vectorstore from docs/ ...")
    build_vectorstore()
    print("✅ Done! Vectorstore saved.")
