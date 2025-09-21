import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from langchain.chains import RetrievalQA
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# OpenAI (cloud) or Ollama (local) for the LLM
def _get_llm():
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if openai_key:
        from langchain_openai import ChatOpenAI
        # pick a small, cheap model name you have access to
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    else:
        
        try:
            from langchain_ollama import ChatOllama
            return ChatOllama(model="llama3", temperature=0.0)
        except Exception as e:
            raise RuntimeError(
                "No OPENAI_API_KEY and Ollama not available. "
                "Either set an OpenAI key or install & run Ollama."
            ) from e

load_dotenv()

INDEX_DIR = Path("index")
EMBED_MODEL_FILE = INDEX_DIR / "embedding_model.txt"
if EMBED_MODEL_FILE.exists():
    EMBED_MODEL = EMBED_MODEL_FILE.read_text().strip()
else:
    EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_retriever(k: int = 4):
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectordb = FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectordb.as_retriever(search_kwargs={"k": k})

# A concise, grounded prompt
PROMPT = PromptTemplate.from_template(
    """You are an assistant for InfoTech College. Use ONLY the provided context.
If the answer isn't in the context, say you don't know and suggest contacting the college.

Question: {question}
Context:
{context}

Answer clearly and concisely:"""
)

def get_chain():
    # load embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = FAISS.load_local("index", embeddings, allow_dangerous_deserialization=True)

    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

     # debugging: print retrieved docs for every query
    def debug_retriever(query):
        docs = retriever.invoke(query)
        print(f"\n Query: {query}")
        if not docs:
            print(" No documents retrieved!")
        else:
            for i, doc in enumerate(docs, 1):
                print(f"\n--- Doc {i} ---")
                print(doc.page_content[:300], "...")
                print("Source:", doc.metadata)
        return docs
    
    llm = OllamaLLM(model="llama3", temperature=0.0)
    
    prompt_template ="""You are a helpful assistant for answering questions about InfoTech.
    Use the context below to answer the question. If you don't know, say " I'm sorry, I don't know."

    Context:
    {context}

    Question: {question}
    Answer:"""

    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type="stuff",
        chain_type_kwargs={"prompt": PROMPT},
    )

    return chain, debug_retriever
        
# Public function used by API/Streamlit
def answer_question(question: str) -> dict:
    chain, _ = get_chain()
    out = chain.invoke({"query": question})
    print("DEBUG OUT:", out)
    # Normalize output keys across LC versions
    answer = out.get("result") or out.get("output_text")
    srcs = out.get("source_documents", [])
    sources = []
    for d in srcs:
        meta = d.metadata or {}
        sources.append({
            "source": meta.get("source", "unknown"),
            "page": meta.get("page", None),
        })
    return {"answer": answer, "sources": sources}

if __name__ == "__main__":
    print("Running in manual test mode(type 'exit' to quit).")
    chain, debug_retriever = get_chain()
    try:
        while True:   
            q = input("You: ")
            if q.lower() in {"exit", "quit", "bye"}:
                print("Bot: Goodbye!")
                break
            resp = chain.invoke({"query": q})
            print("Bot:", resp["result"])
    except KeyboardInterrupt:
            print("\nBot: Chat ended.")
            
            
