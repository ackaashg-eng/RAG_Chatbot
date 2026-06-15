import os
import fitz  # PyMuPDF
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

PDF_PATH = "your_document.pdf"   # <-- change this to your PDF filename
CHROMA_DIR = "./chroma_db"

def load_pdf(path: str) -> str:
    """Extract all text from a PDF using PyMuPDF."""
    doc = fitz.open(path)
    return "\n\n".join(page.get_text() for page in doc)

def ingest():
    print("📄 Loading PDF...")
    raw_text = load_pdf(PDF_PATH)

    print("✂️  Chunking text...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,       # characters per chunk
        chunk_overlap=150,     # overlap to preserve context at boundaries
    )
    chunks = splitter.create_documents([raw_text])
    print(f"   → {len(chunks)} chunks created")

    print("🔢 Embedding and storing in ChromaDB...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"✅ Done! Vector store saved to '{CHROMA_DIR}'")

if __name__ == "__main__":
    ingest()
