"""
app.py
Minimal Streamlit chat interface for the RAG document Q&A pipeline.

Run with:
    streamlit run app.py
"""

import streamlit as st
from rag_pipeline import RAGPipeline

st.set_page_config(page_title="Document Q&A Chatbot", page_icon="📄", layout="centered")

st.title("📄 Document Q&A Chatbot")
st.caption("Ask questions about your documents. Answers are grounded strictly in the ingested PDFs, with citations.")

@st.cache_resource
def get_pipeline():
    return RAGPipeline()

pipeline = get_pipeline()

if not pipeline.is_ready():
    st.warning(
        "No documents indexed yet. Add PDFs to the `docs/` folder and run "
        "`python ingest.py` in your terminal, then refresh this page."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s['document']}**, page {s['page']}")

# Chat input
if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            result = pipeline.answer(question)
        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("Sources"):
                for s in result["sources"]:
                    st.markdown(f"- **{s['document']}**, page {s['page']}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        }
    )

with st.sidebar:
    st.header("About")
    st.write(
        "This chatbot answers questions using only the content of the PDFs "
        "you've ingested. If the answer isn't in the documents, it will say so "
        "instead of guessing."
    )
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()
