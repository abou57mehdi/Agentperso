import os
from langchain_community.vectorstores import Chroma
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

DB_DIR = "chroma_db"

# 1) Check vector DB exists
if not os.path.exists(DB_DIR):
    print("❌ No chroma_db found. Run ingest.py first!")
    exit(1)

# 2) Retriever
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 4})

# 3) DeepSeek LLM via OpenRouter
llm = ChatOpenAI(
    model="deepseek/deepseek-chat-v3-0324:free",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),  # must set this
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0,
)

# 4) Prompt
template = """Answer using only the provided context.
If the answer is not in the context, say "I don't know".
Always show short citations like (Source: filename, page).
Context:
{context}
Question: {question}
Answer:"""
prompt = PromptTemplate.from_template(template)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True,
)

# 5) Interactive loop
while True:
    query = input("\nAsk a question (or 'exit'): ")
    if query.lower() in ["exit", "quit"]:
        break
    res = qa.invoke({"query": query})
    print("\n🤖 Answer:", res["result"])
    print("\n📚 Sources:")
    for d in res["source_documents"]:
        meta = d.metadata
        print("-", meta.get("source", "unknown"))
