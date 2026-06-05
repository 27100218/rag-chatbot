# Multi-Mode RAG Chatbot

A PDF-grounded Retrieval-Augmented Generation (RAG) chatbot built with LangChain, ChromaDB, and Gemini, served through Streamlit. Upload a PDF and ask questions about it across three switchable retrieval strategies, with a built-in LLM-as-critic that scores every answer for quality.

> **Live demo:** _add your Streamlit / HuggingFace Spaces link here_

## What it does

Upload any PDF, pick a retrieval mode, and chat with the document. The app chunks and embeds the PDF, retrieves relevant context, and answers with Gemini — then quietly grades its own answer so you can compare modes.

## Retrieval modes

- **RAG** — vanilla retrieval: embed the query, pull the top-k chunks from ChromaDB, answer from that context.
- **RAG-Fusion** — generate multiple paraphrases of the query, retrieve for each, then merge the result lists with **Reciprocal Rank Fusion (RRF)** so chunks that rank highly across several queries float to the top.
- **RAG-Fusion with Routing** — an LLM router first classifies the query and dispatches it to the right chain: `summarization`, `code_generation`, `web_search` (Tavily fallback for current info), or plain `rag`.

## Evaluation

An **LLM-as-critic** scores each response from 0–100 on relevance, accuracy, completeness, and clarity. Scores are tracked per mode so you can benchmark which retrieval strategy works best on a given document (see **Show Critic Scores** in the sidebar).

## Tech stack

- **LLM:** Google Gemini 2.0 Flash (via `langchain-google-genai`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector store:** ChromaDB
- **Orchestration:** LangChain (LCEL chains)
- **Web fallback:** Tavily
- **UI:** Streamlit

## Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/27100218/<repo-name>.git
cd <repo-name>

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API keys
mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# then edit .streamlit/secrets.toml and paste your own keys

# 5. Run
streamlit run app.py
```

### API keys

The app reads keys from Streamlit secrets first, then environment variables:

- `GEMINI_API_KEYS` — one or more Gemini keys, comma-separated. The app rotates through them to spread request volume.
- `TAVILY_API_KEY` — for the web-search fallback.

For **local** runs, put them in `.streamlit/secrets.toml` (copy the example file).
For **HuggingFace Spaces / Streamlit Cloud**, set them as repository secrets in the Space/app settings — no `secrets.toml` needed.

> Keys are never hardcoded and `.streamlit/secrets.toml` is gitignored. Do not commit real keys.

## Usage

1. Pick a retrieval mode in the sidebar.
2. Upload a PDF and wait for the "PDF loaded: N chunks" confirmation.
3. Ask questions in the chat box.
4. Click **Show Critic Scores** to compare average answer quality across modes.
