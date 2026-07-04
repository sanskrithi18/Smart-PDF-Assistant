# 📄 Smart PDF Assistant (RAG)

An AI-powered PDF Question Answering application built using **Retrieval-Augmented Generation (RAG)**. Upload any PDF and ask questions in natural language. The application retrieves the most relevant information from the document and uses a Large Language Model (LLM) to generate accurate answers.

---

## 🚀 Features

- 📄 Upload any PDF document
- 🤖 Ask questions in natural language
- 🔍 Semantic search using vector embeddings
- 🧠 Retrieval-Augmented Generation (RAG)
- ⚡ Fast similarity search using FAISS
- 💬 Chat-style interface built with Streamlit
- ☁️ Powered by Groq Llama 3.3

---

## 🏗️ Architecture

```
PDF
 │
 ▼
PyPDFLoader
 │
 ▼
Text Splitter
 │
 ▼
Embeddings (MiniLM)
 │
 ▼
FAISS Vector Store
 │
 ▼
Relevant Chunks
 │
 ▼
Groq Llama 3.3
 │
 ▼
Answer
```

---

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- Hugging Face Embeddings
- FAISS
- Groq (Llama 3.3)
- PyPDF
- python-dotenv

---

## 📂 Project Structure

```
Smart-PDF-Assistant/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
│
├── data/
├── experiments/
└── screenshots/
```

---

## 📸 Screenshots

### Home Screen

![Home](screenshots/home.png)

### AI Answer

![Answer](screenshots/answer.png)

---

## ⚙️ Installation

```bash
git clone https://github.com/yourusername/Smart-PDF-Assistant.git

cd Smart-PDF-Assistant

python -m venv .venv

source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

Run the application:

```bash
streamlit run app.py
```

---

## 💡 How It Works

1. Upload a PDF.
2. The document is split into smaller chunks.
3. Each chunk is converted into vector embeddings.
4. FAISS stores these embeddings.
5. When a user asks a question, the most relevant chunks are retrieved.
6. Groq Llama 3.3 generates an answer using only the retrieved context.

---

## 🔮 Future Improvements

- Multiple PDF support
- Source page citations
- Conversation memory
- PDF summarization
- Deployment on Streamlit Cloud

---

## 👩‍💻 Author

**Sanskrithi Raikote**

LinkedIn: *(Add your LinkedIn URL)*

GitHub: *(Add your GitHub profile URL after creating it)*