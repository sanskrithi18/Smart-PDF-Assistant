from langchain_community.document_loaders import PyPDFLoader

# Load the PDF
loader = PyPDFLoader("../data/Sanskrithi_resume.pdf")

# Read all pages
documents = loader.load()

# Print total pages
print(f"Total Pages: {len(documents)}")

print("\n----- First Page -----\n")

# Print the text from the first page
print(documents[0].page_content)