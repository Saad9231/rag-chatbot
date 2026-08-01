"""
Universal RAG Chatbot
=====================
A production-ready, domain-agnostic RAG chatbot.
Drop in any documents (PDF, TXT, MD, DOCX, HTML) and start chatting.

Requirements:
    pip install langchain chromadb sentence-transformers pypdf python-docx beautifulsoup4
    # Or for OpenAI embeddings:
    pip install langchain-openai

Usage:
    python rag_chatbot.py --ingest ./my_docs
    python rag_chatbot.py --chat
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

# ─── LangChain Imports ───
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ─── Embeddings (Choose one) ───
# Option A: Free, local, privacy-preserving (runs on CPU/GPU)
try:
    from langchain.embeddings import HuggingFaceEmbeddings
    DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    USE_LOCAL_EMBEDDINGS = True
except ImportError:
    USE_LOCAL_EMBEDDINGS = False

# Option B: OpenAI (requires API key)
try:
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

# ─── Document Loaders ───
try:
    from langchain.document_loaders import (
        PyPDFLoader,
        TextLoader,
        UnstructuredMarkdownLoader,
        UnstructuredHTMLLoader,
        Docx2txtLoader,
        DirectoryLoader
    )
    HAS_LOADERS = True
except ImportError:
    HAS_LOADERS = False


# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

@dataclass
class RAGConfig:
    """Central configuration for the RAG pipeline."""

    # Paths
    persist_dir: str = "./chroma_db"
    docs_dir: str = "./documents"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Retrieval
    top_k: int = 4
    search_type: str = "mmr"  # "similarity" or "mmr"
    fetch_k: int = 20  # For MMR: docs to fetch before diversity pruning
    lambda_mult: float = 0.5  # For MMR: diversity vs relevance balance

    # LLM (OpenAI)
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.1

    # Local embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Prompt
    system_prompt: str = """You are a helpful, accurate assistant. Answer the user's question 
using ONLY the provided context. If the answer is not in the context, say "I don't have 
enough information to answer that." Be concise but complete. Cite sources when possible.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


# ═══════════════════════════════════════════════════════════════
# DOCUMENT PROCESSING
# ═══════════════════════════════════════════════════════════════

class DocumentProcessor:
    """Handles loading, chunking, and preparing documents for the vector store."""

    LOADER_MAP = {
        '.pdf': PyPDFLoader,
        '.txt': TextLoader,
        '.md': UnstructuredMarkdownLoader,
        '.html': UnstructuredHTMLLoader,
        '.htm': UnstructuredHTMLLoader,
        '.docx': Docx2txtLoader,
    }

    def __init__(self, config: RAGConfig):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]
        )

    def load_file(self, file_path: Path) -> List[Document]:
        """Load a single file using the appropriate loader."""
        ext = file_path.suffix.lower()
        loader_cls = self.LOADER_MAP.get(ext)

        if not loader_cls:
            print(f"⚠️  Unsupported file type: {ext}. Skipping {file_path}")
            return []

        try:
            loader = loader_cls(str(file_path))
            docs = loader.load()
            # Add metadata
            for doc in docs:
                doc.metadata.update({
                    "source": str(file_path),
                    "filename": file_path.name,
                    "file_type": ext,
                })
            return docs
        except Exception as e:
            print(f"❌ Error loading {file_path}: {e}")
            return []

    def load_directory(self, directory: str) -> List[Document]:
        """Load all supported documents from a directory."""
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        all_docs = []
        for file_path in dir_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.LOADER_MAP:
                docs = self.load_file(file_path)
                all_docs.extend(docs)

        print(f"📄 Loaded {len(all_docs)} raw documents from {directory}")
        return all_docs

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into semantically meaningful chunks."""
        chunks = self.text_splitter.split_documents(documents)
        print(f"✂️  Split into {len(chunks)} chunks")
        return chunks


# ═══════════════════════════════════════════════════════════════
# VECTOR STORE
# ═══════════════════════════════════════════════════════════════

class VectorStoreManager:
    """Manages the ChromaDB vector store lifecycle."""

    def __init__(self, config: RAGConfig):
        self.config = config
        self.embeddings = self._get_embeddings()
        self.store = None

    def _get_embeddings(self):
        """Initialize embedding model (local or OpenAI)."""
        if USE_LOCAL_EMBEDDINGS:
            print(f"🔧 Using local embeddings: {self.config.embedding_model}")
            return HuggingFaceEmbeddings(
                model_name=self.config.embedding_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
        elif HAS_OPENAI and os.getenv("OPENAI_API_KEY"):
            print("🔧 Using OpenAI embeddings")
            return OpenAIEmbeddings()
        else:
            raise RuntimeError(
                "No embedding backend available.\n"
                "Install sentence-transformers for local embeddings, \n"
                "or set OPENAI_API_KEY for OpenAI embeddings."
            )

    def create_store(self, documents: List[Document]) -> Chroma:
        """Create a new vector store from documents."""
        print("📦 Building vector store...")
        self.store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.config.persist_dir,
            collection_metadata={"hnsw:space": "cosine"}
        )
        self.store.persist()
        print(f"💾 Vector store saved to: {self.config.persist_dir}")
        return self.store

    def load_store(self) -> Optional[Chroma]:
        """Load an existing vector store."""
        if not Path(self.config.persist_dir).exists():
            return None

        print(f"📂 Loading existing vector store from: {self.config.persist_dir}")
        self.store = Chroma(
            persist_directory=self.config.persist_dir,
            embedding_function=self.embeddings
        )
        count = self.store._collection.count()
        print(f"📊 Store contains {count} document chunks")
        return self.store

    def get_retriever(self):
        """Get a configured retriever from the store."""
        if not self.store:
            raise RuntimeError("Vector store not initialized. Run ingest first.")

        search_kwargs = {"k": self.config.top_k}

        if self.config.search_type == "mmr":
            search_kwargs.update({
                "fetch_k": self.config.fetch_k,
                "lambda_mult": self.config.lambda_mult
            })

        return self.store.as_retriever(
            search_type=self.config.search_type,
            search_kwargs=search_kwargs
        )


# ═══════════════════════════════════════════════════════════════
# LLM & CHAIN
# ═══════════════════════════════════════════════════════════════

class RAGChain:
    """The main RAG query engine."""

    def __init__(self, config: RAGConfig, retriever):
        self.config = config
        self.retriever = retriever
        self.chain = self._build_chain()

    def _get_llm(self):
        """Initialize the language model."""
        if HAS_OPENAI and os.getenv("OPENAI_API_KEY"):
            print(f"🤖 Using OpenAI model: {self.config.llm_model}")
            return ChatOpenAI(
                model=self.config.llm_model,
                temperature=self.config.temperature
            )
        else:
            raise RuntimeError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable.\n"
                "For a fully local setup, swap ChatOpenAI with a local LLM like Ollama or llama.cpp"
            )

    def _build_chain(self):
        """Build the RetrievalQA chain."""
        prompt = PromptTemplate.from_template(self.config.system_prompt)

        return RetrievalQA.from_chain_type(
            llm=self._get_llm(),
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt},
            verbose=False
        )

    def query(self, question: str) -> Dict[str, Any]:
        """Execute a RAG query and return structured results."""
        result = self.chain.invoke({"query": question})

        # Format response
        sources = []
        for doc in result.get("source_documents", []):
            sources.append({
                "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "filename": doc.metadata.get("filename", "Unknown")
            })

        return {
            "answer": result["result"],
            "sources": sources,
            "question": question
        }


# ═══════════════════════════════════════════════════════════════
# CLI INTERFACE
# ═══════════════════════════════════════════════════════════════

class ChatbotCLI:
    """Interactive command-line chat interface."""

    def __init__(self, rag_chain: RAGChain):
        self.rag_chain = rag_chain
        self.history: List[Dict] = []

    def print_banner(self):
        print("""
╔═══════════════════════════════════════════════════════╗
║           🤖 Universal RAG Chatbot                    ║
║     Type your question, or 'quit' to exit             ║
╚═══════════════════════════════════════════════════════╝
        """)

    def print_response(self, result: Dict):
        print(f"\n🤖 {result['answer']}\n")

        if result["sources"]:
            print("📚 Sources:")
            for i, src in enumerate(result["sources"], 1):
                print(f"   [{i}] {src['filename']}")
            print()

    def run(self):
        self.print_banner()

        while True:
            try:
                question = input("👤 You: ").strip()

                if not question:
                    continue

                if question.lower() in {"quit", "exit", "q", "bye"}:
                    print("👋 Goodbye!")
                    break

                if question.lower() == "history":
                    self._show_history()
                    continue

                print("⏳ Thinking...")
                result = self.rag_chain.query(question)
                self.history.append(result)
                self.print_response(result)

            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}\n")

    def _show_history(self):
        if not self.history:
            print("\n📭 No history yet.\n")
            return

        print("\n📜 Chat History:")
        for i, entry in enumerate(self.history, 1):
            print(f"\n--- Turn {i} ---")
            print(f"Q: {entry['question']}")
            print(f"A: {entry['answer'][:200]}...")
        print()


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Universal RAG Chatbot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest documents
  python rag_chatbot.py --ingest ./my_documents

  # Start chat session
  python rag_chatbot.py --chat

  # Ingest and chat in one go
  python rag_chatbot.py --ingest ./docs --chat
        """
    )
    parser.add_argument("--ingest", metavar="DIR", help="Directory of documents to ingest")
    parser.add_argument("--chat", action="store_true", help="Start interactive chat")
    parser.add_argument("--query", help="Single query mode (non-interactive)")
    parser.add_argument("--store", default="./chroma_db", help="Vector store path")
    parser.add_argument("--chunk-size", type=int, default=512, help="Document chunk size")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve")

    args = parser.parse_args()

    # Initialize config
    config = RAGConfig(
        persist_dir=args.store,
        chunk_size=args.chunk_size,
        top_k=args.top_k
    )

    # ─── INGEST ───
    if args.ingest:
        if not HAS_LOADERS:
            print("❌ Document loaders not installed. Run: pip install pypdf python-docx beautifulsoup4")
            sys.exit(1)

        processor = DocumentProcessor(config)
        raw_docs = processor.load_directory(args.ingest)

        if not raw_docs:
            print("❌ No documents found to ingest.")
            sys.exit(1)

        chunks = processor.chunk_documents(raw_docs)

        store_manager = VectorStoreManager(config)
        store_manager.create_store(chunks)

    # ─── CHAT / QUERY ───
    if args.chat or args.query:
        store_manager = VectorStoreManager(config)
        store = store_manager.load_store()

        if not store:
            print(f"❌ No vector store found at {config.persist_dir}")
            print("   Run with --ingest first to create the knowledge base.")
            sys.exit(1)

        retriever = store_manager.get_retriever()
        rag_chain = RAGChain(config, retriever)

        if args.query:
            # Single query mode
            result = rag_chain.query(args.query)
            print(json.dumps(result, indent=2))
        else:
            # Interactive mode
            cli = ChatbotCLI(rag_chain)
            cli.run()

    if not any([args.ingest, args.chat, args.query]):
        parser.print_help()


if __name__ == "__main__":
    main()
