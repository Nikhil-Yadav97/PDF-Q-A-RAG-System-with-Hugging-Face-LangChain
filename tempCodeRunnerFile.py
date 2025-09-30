
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings   # NEW import
from langchain_community.vectorstores import Chroma       # NEW import
from langchain.schema import Document

from langchain_community.document_loaders import PyMuPDFLoader

loader = PyMuPDFLoader("english.pdf")
docs = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = []
for doc in docs:
    chunks.extend(splitter.split_text(doc.page_content))

# Wrap chunks in Document objects
embdocs = [Document(page_content=chunk) for chunk in chunks]

# Use HuggingFace embeddings (new import path)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Convert Document -> text
texts = [d.page_content for d in embdocs]

# Create Chroma vectorstore
vectorstore = Chroma.from_texts(
    texts,
    embedding_model,
    persist_directory="./chroma_db"
)

print("✅ Vector DB created with", vectorstore._collection.count(), "documents")
