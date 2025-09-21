import os
from pathlib import Path
from tqdm import tqdm

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

DATA_DIR = Path("data")
INDEX_DIR = Path("index")

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)

# Use a fast, small, local embedding model (no API needed)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_documents(data_dir: Path):
    docs = []
    for p in data_dir.rglob("*"):
        if p.suffix.lower() in [".pdf"]:
            loader = PyPDFLoader(str(p))
            docs.extend(loader.load())
        elif p.suffix.lower() in [".txt", ".md"]:
            loader = TextLoader(str(p), autodetect_encoding=True)
            docs.extend(loader.load())
    return docs

def main():
    if not any(DATA_DIR.glob("*")):
        print(f"Warning: No files found in {DATA_DIR}/")
        print("Please add some PDF, TXT or MD files before running this script.")
        return
    
    try:
        print("Loading documents...")
        raw_docs = load_documents(DATA_DIR)
        if not raw_docs:
            print("No supported documents found. Add PDF, TXT or MD files.")
            return

        print(f"Loaded {len(raw_docs)} documents. Splitting...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_documents(raw_docs)
        print(f"Created {len(chunks)} chunks.")

        print("Embedding and indexing with FAISS...")
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        vectordb = FAISS.from_documents(chunks, embeddings)

        # Save both index + metadata
        vectordb.save_local(str(INDEX_DIR))
        (INDEX_DIR / "embedding_model.txt").write_text(EMBED_MODEL)
        print(f"Index saved to {INDEX_DIR}/")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
