# TechVault RAG Chatbot — Complete Usage Guide

## Package Contents

```
rag_chatbot_package/
├── rag_chatbot.py          # CLI chatbot engine
├── app_streamlit.py        # Beautiful web UI
├── requirements.txt        # All dependencies
├── store_policies.md       # TechVault store policies
├── store_products.md       # TechVault product catalog
├── store_faq.md            # TechVault FAQ
├── README.md               # Full documentation
└── QUICKSTART.md           # Quick start guide
```

---

## Installation (One-Time Setup)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Set OpenAI API Key

**Linux/Mac:**
```bash
export OPENAI_API_KEY="sk-your-key-here"
```

**Windows CMD:**
```cmd
set OPENAI_API_KEY=sk-your-key-here
```

**Windows PowerShell:**
```powershell
$env:OPENAI_API_KEY="sk-your-key-here"
```

Get your key at: https://platform.openai.com/api-keys

---

## Method 1: Web UI (Recommended)

### Start the Web App
```bash
streamlit run app_streamlit.py
```

Browser opens automatically at http://localhost:8501

### How to Use the Web UI

1. **Upload Documents** (Left Sidebar)
   - Click "Browse files"
   - Select documents (PDF, TXT, MD, HTML, DOCX)
   - Click "Ingest Documents"
   - Wait for green "Ready" badge

2. **Chat**
   - Type question in chat box
   - Press Enter
   - Bot answers with source citations

3. **View Sources**
   - Click "View Sources" below any answer
   - See exact document and chunk used

4. **Settings**
   - Top-K: How many chunks to retrieve
   - Temperature: Creativity vs accuracy

### Web UI Features
- Drag & drop file upload
- Real-time store status
- Source attribution for every answer
- Chat history preserved
- Suggested question buttons
- Mobile responsive

---

## Method 2: Command Line (CLI)

### Ingest Documents
```bash
python rag_chatbot.py --ingest ./my_documents
```

### Interactive Chat
```bash
python rag_chatbot.py --chat
```

### Single Query
```bash
python rag_chatbot.py --query "What is the return policy?"
```

---

## Sample Questions for TechVault

**Products:**
- How much is the NovaPhone 15 Pro?
- What colors does the FitTrack Pro come in?
- Tell me about the GameStation 5
- What laptops under $1000?

**Policies:**
- What is the return policy?
- How long do refunds take?
- What is TechVault Care+?
- Do you price match?

**Shipping:**
- Do you ship internationally?
- How much is shipping under $50?
- How do I track my order?

**Support:**
- Do you offer student discounts?
- How do I contact support?
- My laptop won't turn on
- How do I claim warranty?

---

## Customization

### Use Your Own Documents
1. Add your documents (PDF, Word, HTML, TXT, Markdown)
2. Re-ingest: python rag_chatbot.py --ingest .
3. Start chatting!

### Change Personality
Edit the system prompt in rag_chatbot.py or app_streamlit.py

### Adjust Chunk Size
Edit RAGConfig: chunk_size=1024 (default 512)

### Use Different LLM
OpenAI models: gpt-4o, gpt-4o-mini, gpt-3.5-turbo
Fully local: Install Ollama, use Ollama(model="llama3.1")

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| No embedding backend | pip install sentence-transformers |
| API key not found | Set OPENAI_API_KEY environment variable |
| No vector store | Run --ingest first |
| Slow responses | Use gpt-4o-mini, reduce chunk_size |
| Streamlit not found | pip install streamlit |

---

## Quick Reference

| Task | Command |
|------|---------|
| Install | pip install -r requirements.txt |
| Set API key | export OPENAI_API_KEY="sk-..." |
| Start web UI | streamlit run app_streamlit.py |
| Ingest docs | python rag_chatbot.py --ingest ./folder |
| Interactive chat | python rag_chatbot.py --chat |
| Single query | python rag_chatbot.py --query "..." |

---

Happy chatting!
