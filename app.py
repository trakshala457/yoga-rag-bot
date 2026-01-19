import streamlit as st
from rag import (
    load_pdf,
    chunk_documents,
    create_vectorstore,
    load_gemini,
    ask_yoga_rag
)

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Yoga RAG Bot",
    layout="centered"
)

st.title("🧘 Yoga Expert Chatbot")
st.write("Ask questions only related to **Yoga**. Non-yoga questions will be rejected.")

# --------------------------------------------------
# Load backend once (cached)
# --------------------------------------------------
@st.cache_resource
def load_backend():
    documents = load_pdf("yoga.pdf")
    chunks = chunk_documents(documents)
    vectorstore = create_vectorstore(chunks)
    gemini = load_gemini()
    return vectorstore, gemini

with st.spinner("Initializing Yoga RAG system..."):
    vectorstore, gemini = load_backend()

# --------------------------------------------------
# User input
# --------------------------------------------------
question = st.text_input("Ask a yoga-related question:")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            answer = ask_yoga_rag(question, vectorstore, gemini)

        if answer.startswith(" Sorry") or answer.startswith(" Please"):
            st.error(answer)
        else:
            st.success(answer)

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
