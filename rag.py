import os
from dotenv import load_dotenv
import google.generativeai as genai

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(" GOOGLE_API_KEY not found in .env file")

genai.configure(api_key=GOOGLE_API_KEY)

# --------------------------------------------------
# Load PDF
# --------------------------------------------------
def load_pdf(pdf_path: str):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f" PDF not found: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    return loader.load()

# --------------------------------------------------
# Chunking 
# --------------------------------------------------
def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks

def chunk_documents(documents):
    chunked_docs = []

    for doc in documents:
        text_chunks = chunk_text(doc.page_content)
        for chunk in text_chunks:
            chunked_docs.append(
                Document(
                    page_content=chunk,
                    metadata=doc.metadata
                )
            )

    print(f" Created {len(chunked_docs)} text chunks")
    return chunked_docs

# --------------------------------------------------
# Create FAISS Vector Store (Semantic Search)
# --------------------------------------------------
def create_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.from_documents(chunks, embeddings)

# --------------------------------------------------
# Load Gemini (Official SDK)
# --------------------------------------------------
def load_gemini():
    return genai.GenerativeModel("gemini-2.5-flash")

# --------------------------------------------------
# Yoga domain check
# --------------------------------------------------
yoga_keywords = [
    "yoga", "asana", "pranayama", "meditation",
    "breathing", "chakra", "surya", "pose"
]

def is_yoga_question(question: str) -> bool:
    return any(word in question.lower() for word in yoga_keywords)

# --------------------------------------------------
# Main RAG Function
# --------------------------------------------------
def ask_yoga_rag(question, vectorstore, gemini):
    if not question.strip():
        return " Please ask a valid question"

    if not is_yoga_question(question):
        return " Sorry, the question is not of my expertise"

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(question)
    
    if not docs:
        return " Sorry, the question is not of my expertise"

    context = "\n".join(doc.page_content for doc in docs)

    prompt = f"""
You are a yoga expert.
Answer ONLY using the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}
"""

    response = gemini.generate_content(prompt)
    return response.text

# --------------------------------------------------
# Run Demo
# --------------------------------------------------
if __name__ == "__main__":
    print(" Loading PDF...")
    documents = load_pdf("yoga.pdf")

    print(" Chunking documents...")
    chunks = chunk_documents(documents)

    print(" Creating vector store...")
    vectorstore = create_vectorstore(chunks)

    print(" Loading Gemini...")
    gemini = load_gemini()

    print("\n---  Yoga Question ---")
    print(ask_yoga_rag("What is Pranayama and its benefits?", vectorstore, gemini))

    print("\n---  Non-Yoga Question ---")
    print(ask_yoga_rag("What is object oriented programming?", vectorstore, gemini))
