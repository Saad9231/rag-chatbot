# 🛒 Developed By Muhammad Saad Iqbal

 | version 0.0.1.
 | Updation daily time to time.


# 🛒 TechVault Shopping Store — RAG Chatbot Quick Start



This package includes a complete RAG chatbot system + sample shopping store documents.

## Files Included

| File | Description |
|------|-------------|
| `rag_chatbot.py` | The universal RAG chatbot engine |
| `requirements.txt` | Python dependencies |
| `README.md` | Full documentation |
| `store_policies.md` | TechVault return, shipping, warranty policies |
| `store_products.md` | TechVault product catalog (laptops, phones, TVs, etc.) |
| `store_faq.md` | Frequently asked questions & support info |

---

## 🚀 Try It Now (3 Steps)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Ingest the Store Documents
```bash
python rag_chatbot.py --ingest .
```
This will load all the store documents into the vector database.

### Step 3: Chat with Your Store Bot
```bash
python rag_chatbot.py --chat
```

---

## 💬 Example Questions to Ask

Try these questions after ingestion:

- "What is the return policy?"
- "How much is the NovaPhone 15 Pro?"
- "Do you ship internationally?"
- "What is TechVault Care+?"
- "My laptop won't turn on, what should I do?"
- "What colors does the FitTrack Pro come in?"
- "How long do refunds take?"
- "Do you offer student discounts?"

---

## 🔄 Replace with Your Own Store

To use this for your own store:
1. Delete the `store_*.md` files
2. Add your own documents (PDF, TXT, MD, DOCX, HTML)
3. Re-run: `python rag_chatbot.py --ingest .`
4. Start chatting: `python rag_chatbot.py --chat`

---

## 🔑 Set Your OpenAI API Key

The chatbot uses OpenAI for the LLM. Set your key:

```bash
# Linux/Mac
export OPENAI_API_KEY="your-key-here"

# Windows
set OPENAI_API_KEY=your-key-here
```

For a fully offline setup, edit `rag_chatbot.py` to use Ollama or llama.cpp instead.

---

*Happy chatting! 🤖*
