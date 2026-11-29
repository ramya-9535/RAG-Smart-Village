
from flask import Flask, render_template, request, jsonify

from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

app = Flask(__name__)

# Initialize the existing RAG application
print("Loading documents...")

docs = load_all_documents("data")

print("Loading FAISS vector store...")

store = FaissVectorStore("faiss_store")
store.load()

print("Initializing RAG search...")

rag_search = RAGSearch()

print("RAG application is ready!")


# Display frontend
@app.route("/")
def home():
    return render_template("index.html")


# Receive question from frontend
@app.route("/ask", methods=["POST"])
def ask_question():

    try:
        data = request.get_json()

        question = data.get("question", "").strip()

        if not question:
            return jsonify({
                "error": "Please enter a question."
            }), 400

        # Call your existing RAG method
        summary = rag_search.search_and_summarize(
            question,
            top_k=3
        )

        return jsonify({
            "answer": summary
        })

    except Exception as e:

        print("Error:", str(e))

        return jsonify({
            "error": "Unable to generate an answer. Please try again."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
