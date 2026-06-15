# PDF Q&A RAG Chatbot

A simple RAG (Retrieval-Augmented Generation) chatbot that answers questions about your PDF using LangChain, ChromaDB, and Claude.

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your API keys
Edit `.env` and fill in your keys:
```
ANTHROPIC_API_KEY=your_anthropic_key_here
OPENAI_API_KEY=your_openai_key_here
```

### 3. Add your PDF
Place your PDF in this folder and update `PDF_PATH` in `ingest.py`:
```python
PDF_PATH = "your_document.pdf"
```

### 4. Ingest your PDF (run once)
```bash
python ingest.py
```
This reads your PDF, chunks it, embeds it, and saves it to ChromaDB.

### 5. Run the chat app
```bash
chainlit run app.py
```
Open http://localhost:8000 in your browser and start asking questions!

## Project Structure
```
pdf-qa/
├── .env            # API keys (never commit this!)
├── requirements.txt
├── ingest.py       # One-time PDF ingestion script
├── app.py          # Chainlit chat UI
├── README.md
└── chroma_db/      # Auto-created after running ingest.py
```

## How it works
1. `ingest.py` extracts text from your PDF, splits it into chunks, embeds them with OpenAI, and stores them in ChromaDB.
2. When you ask a question, `app.py` embeds your question, finds the most relevant chunks from ChromaDB, and sends them as context to Claude to generate an answer.
