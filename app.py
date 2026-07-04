import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ---------------------------
# Load Environment Variables
# ---------------------------
load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(
    page_title="Smart PDF Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Smart PDF Assistant")
st.write("Upload a PDF and chat with it!")

# ---------------------------
# Session State
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.header("📂 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type="pdf"
    )

    if uploaded_file:

        with st.spinner("📖 Reading PDF..."):

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                pdf_path = tmp.name

            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=300,
                chunk_overlap=50
            )

            chunks = splitter.split_documents(documents)

            embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            st.session_state.vector_db = FAISS.from_documents(
                chunks,
                embedding_model
            )

        st.success("✅ PDF processed successfully!")

        st.write(f"📄 Pages: {len(documents)}")
        st.write(f"🧩 Chunks: {len(chunks)}")

# ---------------------------
# Display Chat History
# ---------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------
# Chat Input
# ---------------------------
question = st.chat_input("Ask anything about the PDF...")

if question:

    if st.session_state.vector_db is None:
        st.warning("⚠️ Please upload a PDF first.")

    else:

        # Show User Message
        st.chat_message("user").markdown(question)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.spinner("🤖 Thinking..."):

            docs = st.session_state.vector_db.similarity_search(
                question,
                k=2
            )

            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            prompt = f"""
You are a helpful AI assistant.

Answer ONLY from the context below.

If the answer is not found, say:
"I couldn't find that information in the uploaded document."

Context:
{context}

Question:
{question}

Answer:
"""

            response = llm.invoke(prompt)

            answer = response.content

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )