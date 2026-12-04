# 📚 PDF RAG Chatbot

An AI-powered PDF Question Answering Chatbot built using **Retrieval-Augmented Generation (RAG)**, Google Gemini, ChromaDB, and Streamlit.

Ask questions about *Alice's Adventures in Wonderland* and receive context-based answers with source and page citations.

## 🚀 Live Demo

**Live App:** [Open PDF RAG Chatbot](https://pdf-rag-chatbot-io.streamlit.app/)

## ✨ Features

- Ask natural-language questions about a PDF.
- Extract and retrieve relevant document chunks.
- Generate answers using Google Gemini.
- Semantic search using Sentence Transformers.
- Vector storage and retrieval using ChromaDB.
- Display source PDF and page citations.
- Chat history and clear-chat functionality.
- Automatically rebuild ChromaDB from saved embeddings when the database is empty.

## 🛠️ Tech Stack

- Python
- Streamlit
- Google Gemini API
- ChromaDB
- Sentence Transformers
- all-MiniLM-L6-v2
- JSON

## ⚙️ RAG Workflow

1. **PDF Processing:** Extract text from the PDF.
2. **Chunking:** Split extracted text into smaller chunks.
3. **Embedding:** Convert text chunks into vector embeddings.
4. **Vector Database:** Store embeddings and metadata in ChromaDB.
5. **Retrieval:** Retrieve the top 3 relevant chunks for a user question.
6. **Generation:** Send retrieved context to Google Gemini.
7. **Response:** Generate a context-based answer and display source citations.

## 📂 Project Structure

```text
pdf-rag-chatbot/
│
├── app.py
├── generate_answer.py
├── embedded_chunks.json
├── requirements.txt
├── answer_evaluator.py
├── evaluate_answers.py
├── evaluation_report.py
├── answer_evaluation_report.json
├── test_evaluator.py
├── documents/
│   └── python_notes.pdf
└── chroma_db/          # Generated automatically
```

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/sandipshah-git/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

Get an API key from [Google AI Studio](https://aistudio.google.com/apikey).

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## ☁️ Deployment

Deployed using **Streamlit Community Cloud**.

Add the following secret in your Streamlit app settings:

```toml
GEMINI_API_KEY = "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
```

## 🎯 Project Objective

This project demonstrates practical implementation of Retrieval-Augmented Generation, semantic search, vector databases, 
LLM integration, and deployment of an AI-powered application.

## 👨‍💻 Author

**Sandip Shah**

GitHub: [@sandipshah-git](https://github.com/sandipshah-git)
