 #RAG Chatbot

"""
Install requirements:

pip install openai
pip install pymupdf
pip install chromadb
pip install sentence-transformers
pip install langchain
pip install langchain-chroma     
pip install langchain-community
pip install langchain-huggingface

"""

# ============================================================
# IMPORTS
# ============================================================

import os
import sys
import fitz                
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# ============================================================
# CONFIGURATION
# ============================================================

# LM Studio OpenAI-compatible server

BASE_URL = "http://localhost:1234/v1"

API_KEY = "lm-studio"

TEMPERATURE = 0.7

MAX_TOKENS = -1

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

VECTOR_DB_PATH = "./rag_database"

TOP_K = 5

# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_text_from_pdf(pdf_path):

    text = ""

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf):
            page_text = page.get_text()
            text += page_text + "\n"

    return text

# ============================================================
# TEXT CHUNKING
# ============================================================

def create_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " "
        ]
    )

    chunks = splitter.split_text(text)

    return chunks

# ============================================================
# CREATE LANGCHAIN DOCUMENT OBJECTS
# ============================================================

def create_documents(chunks):

    documents = []

    for index, chunk in enumerate(chunks):
        doc = Document(
            page_content=chunk,
            metadata={
                "chunk_id": index
            }
        )
        documents.append(doc)

    return documents

# ============================================================
# CREATE EMBEDDING MODEL
# ============================================================

def get_embedding_model():

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    return embeddings

# ============================================================
# CREATE VECTOR DATABASE
# ============================================================

def create_vector_database(documents):

    embeddings = get_embedding_model()

    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=VECTOR_DB_PATH
    )

    return vector_db

# ============================================================
# LOAD EXISTING VECTOR DATABASE
# ============================================================

def load_vector_database():

    embeddings = get_embedding_model()

    vector_db = Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embeddings
    )

    return vector_db

# ============================================================
# BUILD KNOWLEDGE BASE
# ============================================================

def build_knowledge_base(pdf_path):

    print("\n📄 Reading PDF...")
    text = extract_text_from_pdf(pdf_path)

    print("✂️ Splitting document...")
    chunks = create_chunks(text)

    print(f"Created {len(chunks)} chunks")
    documents = create_documents(chunks)

    print("🧠 Creating embeddings...")
    vector_db = create_vector_database(documents)

    print("✅ Knowledge base created\n")

    return vector_db

# ============================================================
# RETRIEVAL FUNCTION
# ============================================================

def retrieve_context(vector_db, query):

    results = vector_db.similarity_search(
        query,
        k=TOP_K
    )

    return results

# ============================================================
# LM STUDIO CHAT COMPLETION
# ============================================================

def get_lmstudio_client():

    client = OpenAI(
        base_url=BASE_URL,
        api_key=API_KEY
    )

    return client

# ============================================================
# BUILD RAG PROMPT
# ============================================================

def create_rag_prompt(question, retrieved_docs):

    context = ""

    for i, doc in enumerate(retrieved_docs, 1):
        context += f"""
        Source {i}:
        {doc.page_content}
        """

    prompt = f"""

You are a helpful AI assistant.

Answer the question using ONLY the provided context.

If the answer is not present in the context,
say:

"I could not find this information in the document."

=====================
CONTEXT
=====================
{context}

=====================
QUESTION
=====================
{question}

Provide a clear answer.

"""

    return prompt

# ============================================================
# STREAM RESPONSE FROM LM STUDIO
# ============================================================

def generate_answer(client, messages, model):

    print("\n🤖 Assistant:\n")

    answer = ""

    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=True
        )

        for chunk in stream:

            token = (
                chunk
                .choices[0]
                .delta
                .content
                or ""
            )

            print(token, end="", flush=True)

            answer += token

    except Exception as e:
        print("\n❌ Error:", e)

    print("\n")

    return answer

# ============================================================
# GET CURRENT LM STUDIO MODEL
# ============================================================

def get_model_name(client):

    try:
        models = client.models.list()

        if models.data:
            return models.data[0].id

    except Exception:
        pass

    return "local-model"

# ============================================================
# PRINT SOURCES
# ============================================================

def show_sources(docs):

    print("\n📚 Retrieved Sources\n")

    for i, doc in enumerate(docs, 1):
        print(f"-------- Source {i} --------")
        print(doc.page_content[:300])
        print()

# ============================================================
# MAIN CHAT APPLICATION
# ============================================================

def rag_chatbot():

    print(
        """
=================================

 LM Studio RAG Chatbot

=================================

Commands:

/loadpdf path.pdf
/sources
/clear
/quit

=================================
"""
    )

    client = get_lmstudio_client()
    model = get_model_name(client)
    vector_db = None
    history = []
    last_sources = []

    while True:

        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        # -------------------------
        # EXIT
        # -------------------------
        if user_input == "/quit":

            print("Bye!")
            break

        # -------------------------
        # LOAD PDF
        # -------------------------

        if user_input.startswith("/loadpdf"):

            pdf_path = (
                user_input
                .replace("/loadpdf","")
                .strip()
            )

            if not pdf_path:
                print("Please provide PDF path")

                continue

            vector_db = build_knowledge_base(pdf_path)

            continue

        # -------------------------
        # SHOW SOURCES
        # -------------------------


        if user_input == "/sources":


            if last_sources:
                show_sources(last_sources)

            else:
                print("No sources yet.")

            continue

        # -------------------------
        # CLEAR CHAT
        # -------------------------

        if user_input == "/clear":

            history.clear()
            last_sources.clear()
            print("🧹 Chat history cleared.")
            print("📚 Knowledge base remains loaded.")

            continue
        
        # -------------------------
        # CHECK KNOWLEDGE BASE
        # -------------------------

        if vector_db is None:
            print("Please load PDF first")
            print("[Command: /loadpdf filename.pdf]")

            continue

        # -------------------------
        # RETRIEVAL STEP
        # -------------------------

        retrieved_docs = retrieve_context(
            vector_db,
            user_input
        )

        last_sources = retrieved_docs

        # -------------------------
        # AUGMENTATION STEP
        # -------------------------

        rag_prompt = create_rag_prompt(
            user_input,
            retrieved_docs
        )

        history.append(
            {
                "role":"user",
                "content":rag_prompt
            }
        )

        # -------------------------
        # GENERATION STEP
        # -------------------------

        answer = generate_answer(
            client,
            history,
            model
        )

        history.append(
            {
                "role":"assistant",
                "content":answer
            }
        )

# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":

    rag_chatbot()