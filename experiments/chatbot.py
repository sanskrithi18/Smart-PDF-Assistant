import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load API key
load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

# Load PDF
loader = PyPDFLoader("../data/Sanskrithi_resume.pdf")
documents = loader.load()

# Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

# Create embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create vector database
vector_db = FAISS.from_documents(chunks, embedding_model)

# User question
question = "Where did Sanskrithi intern?"

# Retrieve top 2 relevant chunks
docs = vector_db.similarity_search(question, k=2)

# Combine retrieved text
context = "\n\n".join([doc.page_content for doc in docs])

# Prompt for the LLM
prompt = f"""
You are a helpful AI assistant.

Use ONLY the information provided in the context.

If the answer is available in the context, explain it in 2-3 complete sentences.
If the answer is not present, reply:
"I couldn't find that information in the document."

Context:
{context}

Question:
{question}

Answer:
"""
# Ask the LLM
response = llm.invoke(prompt)

print("\nAnswer:\n")
print(response.content)