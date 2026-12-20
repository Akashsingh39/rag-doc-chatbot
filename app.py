"""Streamlit chat UI. Run with:  streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from src.rag import RAGPipeline
from src.rag.loaders import SUPPORTED

st.set_page_config(page_title="Document Q&A (RAG)", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


pipeline = get_pipeline()
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload files", type=[e.lstrip(".") for e in SUPPORTED], accept_multiple_files=True
    )
    if st.button("Index uploaded files", disabled=not uploads):
        with st.spinner("Indexing..."):
            for up in uploads:
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / up.name
                    path.write_bytes(up.getbuffer())
                    n = pipeline.ingest_file(str(path))
                st.success(f"{up.name}: {n} chunks")
    st.divider()
    st.subheader("Indexed")
    for src in pipeline.store.list_sources():
        c1, c2 = st.columns([4, 1])
        c1.write(src)
        if c2.button("✕", key=f"del_{src}"):
            pipeline.store.delete_source(src)
            st.rerun()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.title("📄 Document Q&A")
st.caption("Ask questions about your uploaded documents. Answers are grounded in retrieved passages.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(m["sources"], start=1):
                    st.markdown(f"**[{i}] {s['source']}** (page {s['page']}, score {s['score']})")
                    st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

if question := st.chat_input("Ask something about your documents"):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = pipeline.ask(question, history)
            st.markdown(result["answer"])
            st.session_state.messages.append(
                {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
            )
        except Exception as e:  # surface config/API errors in the UI
            st.error(str(e))
