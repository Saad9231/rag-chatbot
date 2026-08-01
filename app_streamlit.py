"""
TechVault RAG Chatbot — Streamlit Web UI
=========================================
A beautiful, interactive web interface for your RAG chatbot.

Run with:
    streamlit run app_streamlit.py

Requirements:
    pip install streamlit
"""

import os
import time
from pathlib import Path
from typing import List, Dict, Any

import streamlit as st

# Page Config
st.set_page_config(
    page_title="TechVault RAG Chatbot",
    page_icon="shopping_trolley",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .status-ready {
        background: #d4edda;
        color: #155724;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
    }
    .status-empty {
        background: #f8d7da;
        color: #721c24;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
    }
    .source-card {
        background: #fff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 12px;
        margin: 8px 0;
        font-size: 0.85rem;
    }
    .source-title {
        font-weight: 600;
        color: #764ba2;
        margin-bottom: 4px;
    }
    div[data-testid="stChatMessage"] {
        padding: 12px;
        border-radius: 12px;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "store_ready" not in st.session_state:
    st.session_state.store_ready = False
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# Lazy Imports
@st.cache_resource
def get_embeddings():
    try:
        from langchain.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    except ImportError:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings()

@st.cache_resource
def get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.1)

def load_vector_store():
    from langchain.vectorstores import Chroma
    persist_dir = "./chroma_db"
    if not Path(persist_dir).exists():
        return None
    store = Chroma(
        persist_directory=persist_dir,
        embedding_function=get_embeddings()
    )
    return store

def create_vector_store_from_files(uploaded_files):
    from langchain.vectorstores import Chroma
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain.schema import Document
    import shutil

    temp_dir = Path("./temp_uploads")
    temp_dir.mkdir(exist_ok=True)

    all_docs = []
    for file in uploaded_files:
        file_path = temp_dir / file.name
        with open(file_path, "wb") as f:
            f.write(file.getvalue())

        ext = file_path.suffix.lower()
        try:
            if ext == ".pdf":
                from langchain.document_loaders import PyPDFLoader
                loader = PyPDFLoader(str(file_path))
            elif ext == ".txt":
                from langchain.document_loaders import TextLoader
                loader = TextLoader(str(file_path))
            elif ext == ".md":
                from langchain.document_loaders import UnstructuredMarkdownLoader
                loader = UnstructuredMarkdownLoader(str(file_path))
            elif ext in [".html", ".htm"]:
                from langchain.document_loaders import UnstructuredHTMLLoader
                loader = UnstructuredHTMLLoader(str(file_path))
            elif ext == ".docx":
                from langchain.document_loaders import Docx2txtLoader
                loader = Docx2txtLoader(str(file_path))
            else:
                continue

            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = file.name
                doc.metadata["filename"] = file.name
            all_docs.extend(docs)
        except Exception as e:
            st.error(f"Error loading {file.name}: {e}")

    if not all_docs:
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512, chunk_overlap=64,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(all_docs)

    persist_dir = "./chroma_db"
    if Path(persist_dir).exists():
        shutil.rmtree(persist_dir)

    store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"}
    )
    store.persist()
    shutil.rmtree(temp_dir, ignore_errors=True)
    return store

def query_rag(question, store):
    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate

    retriever = store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5}
    )

    prompt = PromptTemplate.from_template("""You are a helpful, accurate assistant for TechVault Electronics store. 
Answer the user's question using ONLY the provided context. If the answer is not in the context, 
say "I don't have enough information to answer that." Be concise but complete.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:""")

    chain = RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    result = chain.invoke({"query": question})

    sources = []
    for doc in result.get("source_documents", []):
        sources.append({
            "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "filename": doc.metadata.get("filename", "Unknown")
        })

    return {"answer": result["result"], "sources": sources}


# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("<div style='text-align:center; font-size:1.5rem; font-weight:700;'>TechVault</div>", unsafe_allow_html=True)
    st.markdown("<div style='text-align:center; color:#666; font-size:0.9rem;'>RAG Chatbot Admin</div>", unsafe_allow_html=True)
    st.divider()

    st.subheader("Store Status")

    if st.session_state.vector_store is None:
        st.session_state.vector_store = load_vector_store()

    if st.session_state.vector_store:
        count = st.session_state.vector_store._collection.count()
        st.session_state.store_ready = True
        st.markdown(f'<span class="status-ready">Ready</span>', unsafe_allow_html=True)
        st.caption(f"{count} document chunks indexed")
    else:
        st.session_state.store_ready = False
        st.markdown(f'<span class="status-empty">Empty</span>', unsafe_allow_html=True)
        st.caption("No documents ingested yet")

    st.divider()

    st.subheader("Upload Documents")
    st.caption("Supported: PDF, TXT, MD, HTML, DOCX")

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "md", "html", "htm", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files and st.button("Ingest Documents", use_container_width=True):
        with st.spinner("Processing documents..."):
            store = create_vector_store_from_files(uploaded_files)
            if store:
                st.session_state.vector_store = store
                st.session_state.store_ready = True
                count = store._collection.count()
                st.success(f"Indexed {count} chunks from {len(uploaded_files)} files!")
                time.sleep(1)
                st.rerun()
            else:
                st.error("No valid documents found to ingest.")

    st.divider()

    st.subheader("Settings")
    st.slider("Top-K Retrieved", 1, 10, 4, key="top_k")
    st.slider("Temperature", 0.0, 1.0, 0.1, key="temperature")

    st.divider()

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Powered by LangChain + OpenAI + ChromaDB | Built with Streamlit")


# ==================== MAIN CONTENT ====================
st.markdown('<div class="main-header">TechVault RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask me anything about our store - products, policies, shipping, returns, and more!</div>', unsafe_allow_html=True)

# Suggested Questions
if not st.session_state.messages:
    st.markdown("##### Try asking:")
    cols = st.columns(3)
    suggestions = [
        "What is the return policy?",
        "How much is NovaPhone 15 Pro?",
        "Do you ship internationally?",
        "What is TechVault Care+?",
        "Do you offer student discounts?",
        "My laptop won't turn on"
    ]

    for i, suggestion in enumerate(suggestions):
        with cols[i % 3]:
            if st.button(suggestion, key=f"suggest_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": suggestion})
                st.rerun()

st.divider()

# Chat Display
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("View Sources"):
                for src in message["sources"]:
                    st.markdown(f"**{src['filename']}**")
                    st.caption(src["content"])

# Input Area
if st.session_state.store_ready:
    if prompt := st.chat_input("Ask about products, policies, shipping..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = query_rag(prompt, st.session_state.vector_store)
                    st.markdown(result["answer"])

                    if result["sources"]:
                        with st.expander("View Sources"):
                            for src in result["sources"]:
                                st.markdown(f"**{src['filename']}**")
                                st.caption(src["content"])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })
                except Exception as e:
                    error_msg = f"Sorry, I encountered an error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                        "sources": []
                    })
        st.rerun()
else:
    st.info("Please upload and ingest documents from the sidebar to start chatting.")
    st.markdown("""
    <div style="background:#f8f9fa; border-radius:12px; padding:20px; margin-top:20px;">
        <h4>Quick Start Guide</h4>
        <ol>
            <li>Upload your store documents in the sidebar</li>
            <li>Click <strong>"Ingest Documents"</strong> to build the knowledge base</li>
            <li>Start asking questions!</li>
        </ol>
        <p style="color:#666; font-size:0.9rem;">
            <strong>Tip:</strong> The sample store documents are already included. 
            Upload store_policies.md, store_products.md, and store_faq.md to get started!
        </p>
    </div>
    """, unsafe_allow_html=True)
