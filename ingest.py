import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.embeddings import SentenceTransformerEmbeddings  # ✅ local embeddings

# ------------------------------
# CONFIG
# ------------------------------
DATA_DIR = "data"       # folder with your PDFs/TXT/MD
DB_DIR = "chroma_db"    # where vector DB will be saved

# ------------------------------
# LOAD DOCUMENTS
# ------------------------------
def load_docs():
    docs = []
    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            path = os.path.join(root, f)
            if f.lower().endswith(".pdf"):
                docs.extend(PyPDFLoader(path).load())
            elif f.lower().endswith(".md"):
                docs.extend(UnstructuredMarkdownLoader(path).load())
            elif f.lower().endswith(".txt"):
                docs.extend(TextLoader(path, encoding="utf-8").load())
    return docs

# ------------------------------
# MAIN
# ------------------------------
if __name__ == "__main__":
    print("📂 Loading documents...")
    raw_docs = load_docs()
    print(f"✅ Loaded {len(raw_docs)} documents")

    print("✂️ Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(raw_docs)
    print(f"✅ Created {len(chunks)} chunks")

    print("🧠 Creating embeddings (local model, no API key required)...")
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    print("💾 Saving to Chroma vector DB...")
    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    vectordb.persist()

    print(f"🎉 All done! Indexed {len(chunks)} chunks → {DB_DIR}")
