import streamlit as st
import os
from rag_utils import build_vectorstore, retrieve
from groq import Groq

# Load Groq API key securely
API_KEY = st.secrets["GROQ_API_KEY"]
client = Groq(api_key=API_KEY)

# App title
st.title("📚 RAG-based PDF Question Answering Chatbot")

# PDF uploader
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file:
    os.makedirs("docs", exist_ok=True)
    filepath = os.path.join("docs", uploaded_file.name)
    with open(filepath, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"✅ {uploaded_file.name} uploaded successfully!")
    
    with st.spinner("Building vectorstore..."):
        build_vectorstore()
    st.success("📂 Vectorstore updated!")

# Ask questions
query = st.text_input("Ask a question about your PDFs")
if query:
    with st.spinner("Retrieving answer..."):
        context_chunks = retrieve(query, top_k=3)
        context = "\n".join(context_chunks)

        prompt = f"Answer the following question using context:\n\nContext:\n{context}\n\nQuestion: {query}"

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response.choices[0].message.content
        st.write("### 🤖 Answer:")
        st.write(answer)

        with st.expander("🔎 Retrieved Context"):
            st.write(context_chunks)
