# app.py
import os
from flask import Flask, render_template, request, jsonify
import requests
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma

# -------------------------------
# Flask app
# -------------------------------
app = Flask(__name__)

# -------------------------------
# Configuration
# -------------------------------
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.0-flash"

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Please set the GEMINI_API_KEY environment variable!")

# -------------------------------
# Helper: Call Google Gemini API
# -------------------------------
def generate_answer(prompt_text):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": API_KEY
    }
    payload = {"contents": [{"parts": [{"text": prompt_text}]}]}

    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        print("❌ Error calling Gemini API:", e)
        return "Error: Could not get an answer from Gemini."

# -------------------------------
# Load local Chroma vector store
# -------------------------------
embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)
vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 4})

# -------------------------------
# Routes
# -------------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    user_question = request.form.get("question")
    if not user_question:
        return jsonify({"answer": "Please enter a question."})

    # Retrieve relevant docs
    retrieved_docs = retriever.get_relevant_documents(user_question)
    if not retrieved_docs:
        return jsonify({"answer": "I don't know. No relevant documents found."})

    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    prompt = f"Answer the question using the context below. If the answer is not in the context, say 'I don't know'.\n\nContext:\n{context}\n\nQuestion: {user_question}\nAnswer:"

    # Call Gemini
    answer = generate_answer(prompt)
    return jsonify({"answer": answer})

# -------------------------------
# Run app
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
