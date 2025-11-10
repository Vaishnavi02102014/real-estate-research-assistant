from uuid import uuid4
from dotenv import load_dotenv
from pathlib import Path
import shutil
import os
import time
import tempfile

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()

# ----------------------------
# Constants
# ----------------------------
CHUNK_SIZE = 1500
EMBEDDING_MODEL = "Alibaba-NLP/gte-base-en-v1.5"
COLLECTION_NAME = "real_estate"
VECTORSTORE_DIR = Path(__file__).parent / "resources/vectorstore"

# Ensure vectorstore directory exists
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

llm = None
vector_store = None

# ----------------------------
# Function: Initialize LLM, Embeddings, VectorDB
# ----------------------------
def initializing_componets():
    global llm, vector_store

    # Initialize LLM and Embeddings
    if llm is None:
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7, max_tokens=500)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"trust_remote_code": True}
    )

    # --- Auto-detect environment ---
    if os.environ.get("STREAMLIT_RUNTIME") or os.environ.get("DEPLOYMENT") == "cloud":
        # Streamlit Cloud → use temporary writable directory
        persist_dir = tempfile.mkdtemp()
    else:
        # Local dev → keep persistent vectorstore
        persist_dir = str(VECTORSTORE_DIR)
    
    # Initialize or Load Vector Store
    if vector_store is None:
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=persist_dir
        )

# ----------------------------
# Function: Reset Vector Store
# ----------------------------
def reset_vectorstore():
    """
    Safely close and delete the vectorstore directory on Windows.
    Prevents PermissionError (WinError 32).
    """
    global vector_store

    # Close vector store if open
    try:
        if vector_store is not None:
            vector_store = None
            time.sleep(0.5)  # brief pause to ensure file handles are released
    except Exception:
        pass

    # Attempt deletion safely
    for attempt in range(3):
        try:
            if os.path.exists(VECTORSTORE_DIR):
                shutil.rmtree(VECTORSTORE_DIR)
            break
        except PermissionError:
            # Wait a bit longer if files are still locked
            time.sleep(1)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Function: Process URLs and store embeddings
# ----------------------------
def process_urls(urls):
    yield "Initializing Components..."
    initializing_componets()

    yield "Resetting Vector Store..."
    reset_vectorstore()
    initializing_componets()  # Reinitialize after deletion

    yield "Loading URLs..."
    loader = WebBaseLoader(urls)
    documents = loader.load()

    yield "Splitting text into chunks..."
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(documents)

    uuids = [str(uuid4()) for _ in range(len(chunks))]
    yield f"Created {len(chunks)} text chunks. Adding to Chroma..."

    vector_store.add_documents(chunks, ids=uuids)
    yield "✅ URLs processed and stored successfully."

# ----------------------------
# Function: Generate Answer
# ----------------------------
def generate_answer(query: str):
    """
    Retrieve relevant chunks from the vector database,
    generate an answer using the LLM, and return answer + sources.
    """
    global vector_store, llm
    if vector_store is None or llm is None:
        return "⚠️ Please process the URLs first before asking a question.", []

    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful AI assistant.
    Use the provided context to answer the question.
    If the answer seems implied or indirectly referenced, you may infer it logically from the context.

    Context:
    {context}

    Question:
    {question}
    """)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    try:
        docs = retriever.invoke(query)
        response = rag_chain.invoke(query)
        answer = response.content
        sources = [docs[0].metadata.get("source", "Unknown source")] if docs else []
        return answer, sources

    except Exception as e:
        return f"⚠️ An error occurred while generating the answer: {e}", []

