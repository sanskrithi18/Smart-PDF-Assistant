from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("../data/Sanskrithi_resume.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print(f"Total Chunks: {len(chunks)}")

print("\n----- First Chunk -----\n")
print(chunks[0].page_content)

print("\n----- Second Chunk -----\n")
print(chunks[1].page_content)