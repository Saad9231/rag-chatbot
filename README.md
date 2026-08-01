# 🤖 Universal RAG Chatbot

A **production-ready, domain-agnostic RAG chatbot**. Drop in any documents and start chatting.
Works with PDFs, Word docs, Markdown, HTML, and plain text.

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Add Your Documents

Create a folder and drop in any files:

```bash
mkdir my_docs
cp *.pdf *.md *.txt *.docx my_docs/
```

### 3. Ingest Documents

```bash
python rag_chatbot.py --ingest ./my_docs
```

### 4. Start Chatting

```bash
# Interactive mode
python rag_chatbot.py --chat

# Or single query
python rag_chatbot.py --query "What is the refund policy?"
```

---

## Features

| Feature | Description |
|---------|-------------|
| **Multi-format** | PDF, TXT, MD, DOCX, HTML |
| **Local Embeddings** | Runs 100% offline with `all-MiniLM-L6-v2` |
| **Smart Chunking** | Recursive splitting with semantic boundaries |
| **MMR Retrieval** | Diverse, non-redundant context fetching |
| **Source Attribution** | Every answer cites its source document |
| **Persistent Store** | ChromaDB saves your index to disk |
| **Configurable** | Chunk size, top-k, prompts — all adjustable |

---

## Configuration

Edit the `RAGConfig` dataclass in `rag_chatbot.py`:

```python
config = RAGConfig(
    chunk_size=512,      # Larger = more context, smaller = more precise
    top_k=4,             # Number of chunks to retrieve
    search_type="mmr",   # "similarity" or "mmr" (diverse results)
    llm_model="gpt-4o-mini",
    temperature=0.1
)
```

---

## Architecture

```
Documents → Load → Chunk → Embed → Vector Store (ChromaDB)
                                              ↑
User Query → Embed → Similarity Search → LLM → Answer + Sources
```

---

## Use It Anywhere

| Scenario | How |
|----------|-----|
| **Customer Support** | Ingest help docs, FAQs, policies |
| **Legal/Compliance** | Ingest contracts, regulations |
| **Research** | Ingest papers, articles |
| **Personal KB** | Ingest notes, bookmarks, ebooks |
| **Enterprise** | Swap local LLM for OpenAI/Azure/GPT-4 |

---

## Going Fully Local (No OpenAI)

To run without any API keys, swap the LLM in `RAGChain._get_llm()`:

```python
# Option 1: Ollama (recommended)
from langchain_community.llms import Ollama
return Ollama(model="llama3.1")

# Option 2: llama.cpp
from langchain_community.llms import LlamaCpp
return LlamaCpp(model_path="./models/llama-2-7b.Q4_K_M.gguf")
```

The embeddings already run locally by default.

---

## Project Structure

```
.
├── rag_chatbot.py      # Main chatbot engine
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── my_docs/            # Your documents
└── chroma_db/          # Auto-generated vector store
```

---

## License

MIT — Use it anywhere, modify freely.
