# SuperEasy 100% Local RAG with Ollama + Email RAG

For maintained GUI, Streamlit and CLI generation, see [request admission and verified model profiles](docs/request-admission.md).

### YouTube Tutorials
- https://www.youtube.com/watch?v=Oe-7dGDyzPM
- https://www.youtube.com/watch?v=vFGng_3hDRk
### Latest YouTube Updated Features
[![IMAGE ALT TEXT HERE](https://img.youtube.com/vi/0X7raD1kISQ/0.jpg)](https://www.youtube.com/watch?v=0X7raD1kISQ)
### Setup
1. git clone https://github.com/AllAboutAI-YT/easy-local-rag.git
2. cd dir
3. pip install -r requirements.txt
4. Install Ollama (https://ollama.com/download)
5. ollama pull llama3 (etc)
6. ollama pull mxbai-embed-large
7. run upload.py (pdf, .txt, JSON)
8. run localrag.py (with query re-write)
9. run localrag_no_rewrite.py (no query re-write)

### Maintained local Chroma setup

- Launch Qt with `python rag_gui.py`. Under **ChromaDB**, choose the directory containing `chroma.sqlite3`, enter or select the exact collection name, and click **Connect**. A new installation suggests the checkout's `chroma` directory and `html_chunks_text_in_documents`. Saved selections take precedence.
- Launch Streamlit with `streamlit run streamlit_app.py`. Both search and generation use `EASY_RAG_CHROMA_DIR` and `EASY_RAG_CHROMA_COLLECTION`. Set them before launching Streamlit. The defaults are `./chroma` and `html_chunks_temp`. Use **Reconnect Chroma on next query** to retry a replaced selection.
- In Streamlit Groq chat, **Enable local speech** prepares audio for the latest accepted answer. Use the browser's audio control to play it. Windows requires an installed Microsoft desktop voice. Linux requires `espeak-ng` or `espeak` on PATH. Local speech uses the system engine and sends no text to a speech service. Launch from the checkout root so `.streamlit/config.toml` keeps audio out of the shared message cache. When that cache setting is missing or too low, the speech toggle is disabled.
- `python groq_lama_chromadb_RAG_ETTS.py --offline-search "query"` uses the checkout's `chroma` directory and `html_chunks_text_in_documents`. `python streamlit_groq_lama_chromadb_RAG_ETTS.py --offline-search "query"` uses `./chroma` and `html_chunks_temp`.
- An empty installation needs an existing populated store or an explicit ingestion run. The maintained watcher and validated CSV importer default to `./chroma` and `html_chunks_text_in_documents`. The CSV importer requires its matching producer provenance sidecar. Point Streamlit at the collection you actually populated.
- If a store is incompatible, use the Chroma version that created it or open a separate compatible store. Check local permissions for access failures and retry after an active operation finishes. Connecting and searching preserve collection metadata and do not apply schema migrations.

### Email RAG Setup
1. git clone https://github.com/AllAboutAI-YT/easy-local-rag.git
2. cd dir
3. pip install -r requirements.txt
4. Install Ollama (https://ollama.com/download)
5. ollama pull llama3 (etc)
6. ollama pull mxbai-embed-large
7. set YOUR email logins in .env (for gmail create app password (video))
9. python collect_emails.py to download your emails
10. python emailrag2.py to talk to your emails

### Latest Updates
- Added Email RAG Support (v1.3)
- Upload.py (v1.2)
   - replaced /n/n with /n 
- New embeddings model mxbai-embed-large from ollama (1.2)
- Rewrite query function to improve retrival on vauge questions (1.2)
- Pick your model from the CLI (1.1)
  - python localrag.py --model mistral (llama3 is default) 
- Talk in a true loop with conversation history (1.1)
   
### My YouTube Channel
https://www.youtube.com/c/AllAboutAI

### What is RAG?
RAG is a way to enhance the capabilities of LLMs by combining their powerful language understanding with targeted retrieval of relevant information from external sources often with using embeddings in vector databases, leading to more accurate, trustworthy, and versatile AI-powered applications

### What is Ollama?
Ollama is an open-source platform that simplifies the process of running powerful LLMs locally on your own machine, giving users more control and flexibility in their AI projects. https://www.ollama.com
