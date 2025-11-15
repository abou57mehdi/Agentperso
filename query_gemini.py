# query_gemini.py
import os
import requests
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma

# -------------------------------
# Configuration
# -------------------------------
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Local embeddings model
GEMINI_MODEL = "gemini-2.0-flash"     # Google Gemini model

# -------------------------------
# Load API key from environment
# -------------------------------
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Please set the GEMINI_API_KEY environment variable!")

print("DEBUG: GEMINI_API_KEY =", API_KEY[:6] + "..." )  # show only first 6 chars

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
        print("DEBUG: Response Status Code:", response.status_code)
        response.raise_for_status()
        data = response.json()

        # Correct path based on working test.py
        return data["candidates"][0]["content"]["parts"][0]["text"]

    except requests.exceptions.RequestException as e:
        print("❌ HTTP Request Error:", e)
        if response is not None:
            print("Response content:", response.text)
        return None


# -------------------------------
# Load local Chroma vector store
# -------------------------------
embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)
vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 8})

# -------------------------------
# Main Loop: Ask Questions
# -------------------------------
print("💡 Local RAG Agent (Chroma + Google Gemini)")
print("Type 'exit' to quit.\n")

while True:
    query = input("Ask a question: ").strip()
    if query.lower() in ["exit", "quit"]:
        break

    # Retrieve relevant docs from Chroma
    retrieved_docs = retriever.get_relevant_documents(query)
    if not retrieved_docs:
        print("⚠️ No relevant documents found.")
        continue

    # Combine context from retrieved documents
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    prompt = (
        f"Answer the question using the context below. "
        f"If the answer is not in the context, say 'I don't know'.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )

    # Call Gemini
    answer = generate_answer(prompt)
    if answer:
        print("\n🟢 Answer:", answer, "\n")
    else:
        print("❌ Failed to get an answer from Gemini.\n")
