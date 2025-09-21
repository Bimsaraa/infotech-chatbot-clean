## InfoTech College RAG Chatbot

This project implements a Retrieval-Augmented Generation (RAG) chatbot using **LangChain**, **FAISS** (vector database), and **LLMs** (Ollama or OpenAI).  
The chatbot is designed to answer questions about InfoTech College using the provided documents.

## Project Structure

infotech-chatbot
├── Data/                      # PDF and other source documents
├── index/                     # Vector database index (FAISS)
├── rag_pipeline.py            # Core RAG pipeline (retriever + generator)
├── build_index.py             # Script to build FAISS index from data
├── check_index.py             # Debug script to inspect the index
├── ui_streamlit.py            # Streamlit frontend for user interaction
├── requirements.txt           # Dependencies
├── .env                       # Environment variables
└── README.md                  # Project documentation

## Installation

To set up the project, follow these steps:

1. Clone the repository:
   ```
   git clone <repository-url>
   cd rag-chatbot
   ```

2. Install backend dependencies:
   ```
   cd backend
   pip install -r requirements.txt
   ```

3. Install frontend dependencies:
   ```
   cd ../frontend
   pip install -r requirements.txt
   ```

## Usage

### Running the Backend

To start the FastAPI backend, navigate to the `backend` directory and run:
```
uvicorn main:app --reload
```
This will start the FastAPI server at `http://127.0.0.1:8000`.

### Running the Frontend

To start the Streamlit frontend, navigate to the `frontend` directory and run:
```
streamlit run ui_streamlit.py
```
This will open the Streamlit application in your web browser