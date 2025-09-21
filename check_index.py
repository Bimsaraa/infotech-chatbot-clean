from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

INDEX_DIR = Path("index")

# load the embedding model name used when building
EMBED_MODEL_FILE = INDEX_DIR / "embedding_model.txt"
if EMBED_MODEL_FILE.exists():
    EMBED_MODEL = EMBED_MODEL_FILE.read_text().strip()
else:
    EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

print(f"Using embedding model: {EMBED_MODEL}")

# try loading FAISS index
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
vectordb = FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)

# check number of documents
print("Number of documents in index:", vectordb.index.ntotal)

# optional: do a sample search
query = "admissions process"
docs = vectordb.similarity_search(query, k=2)
print("\nSample search results for query:", query)
for i, d in enumerate(docs, 1):
    print(f"\n--- Result {i} ---")
    print(d.page_content[:300], "...")
    print("Source:", d.metadata)
