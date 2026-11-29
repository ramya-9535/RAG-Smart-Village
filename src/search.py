
import os
from dotenv import load_dotenv
from src.vectorstore import FaissVectorStore
from langchain_groq import ChatGroq

load_dotenv()


class RAGSearch:

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "openai/gpt-oss-20b"
    ):

        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)

        # Load or build vectorstore
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")

        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from src.data_loader import load_all_documents

            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)

        else:
            self.vectorstore.load()

        # Get Groq API key from .env file
        groq_api_key = os.getenv("GROQ_API_KEY")

        if not groq_api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Please add it to your .env file."
            )

        # Initialize Groq LLM
        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model=llm_model,
            temperature=0
        )

        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:

        # Retrieve relevant documents
        results = self.vectorstore.query(query, top_k=top_k)

        texts = [
            r["metadata"].get("text", "")
            for r in results
            if r["metadata"]
        ]

        context = "\n\n".join(texts)

        if not context:
            return "No relevant documents found."

        # Prepare prompt
        prompt = f"""
You are a helpful AI assistant for the Unified Smart Village application.

Answer the user's question using ONLY the information provided in the context.

User Question:
{query}

Context:
{context}

Instructions:
1. Give a direct answer to the user's question.
2. Use simple and clear English.
3. Start with a short introduction when necessary.
4. Use Markdown headings for different sections.
5. Use bullet points to explain features and functionalities.
6. Use numbered lists for steps or processes.
7. Use Markdown tables only when comparing information.
8. Highlight important terms using bold text.
9. Avoid unnecessary repetition and lengthy paragraphs.
10. Do not generate information that is not available in the context.
11. If the answer is not available in the context, clearly say:
   "The provided document does not contain this information."

Provide a well-organized answer:

"""
        # Generate summary
        response = self.llm.invoke(prompt)

        return response.content
