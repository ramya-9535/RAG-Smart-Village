# 🌱 RAG-Based Unified Smart Village AI Knowledge Assistant

An AI-powered knowledge assistant built using Retrieval-Augmented Generation (RAG) to provide context-aware answers from Unified Smart Village PDF documents.

## 🚀 Project Overview

This project uses RAG architecture to retrieve relevant information from PDF documents and generate meaningful responses using a Large Language Model (LLM).

Users can interact with the application through a simple chatbot interface and ask questions about the Unified Smart Village application.

## ✨ Features

- PDF document loading and processing
- Text chunking and embedding generation
- Semantic search using FAISS
- Context-aware answer generation using Groq LLM
- Interactive chatbot interface
- Persistent chat history
- Individual chat deletion
- Markdown-formatted AI responses

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Sentence Transformers | Text embeddings |
| FAISS | Vector storage and similarity search |
| Groq API | LLM response generation |
| Flask | Web application backend |
| HTML, CSS, JavaScript | Frontend development |

## 🧠 RAG Architecture

1. Load the Unified Smart Village PDF.
2. Split the document into smaller text chunks.
3. Generate embeddings using `all-MiniLM-L6-v2`.
4. Store and index embeddings using FAISS.
5. Retrieve relevant chunks based on the user's query.
6. Pass retrieved context to the Groq LLM.
7. Generate and display a context-aware response.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/RAG-Smart-Village.git
cd RAG-Smart-Village
```

### 2. Install dependencies

Install uv if required, then run:

```bash
uv sync
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

### 4. Add your PDF document

Place your permitted PDF documents inside the `data/` directory.

### 5. Run the application

```bash
uv run --no-sync python app.py
```

Open your browser:

`http://127.0.0.1:5000`

## 📌 Learning Outcomes

- Understanding Retrieval-Augmented Generation.
- Working with vector databases and embeddings.
- Integrating LLM APIs into Python applications.
- Building an end-to-end AI chatbot application.

## 👩‍💻 Author

Developed as part of my learning journey in Generative AI and LLM application development.
