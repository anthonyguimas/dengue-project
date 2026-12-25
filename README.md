# dengue-project

RAG chatbot that answers questions about dengue fever from a PDF, including what its figures show. Built with LangChain, Gemini, Chroma and FastAPI.

> **Study project, not medical advice.** If you have symptoms, see a health professional.

## How it works

```mermaid
flowchart LR
    U[Message] --> C[Classifier]
    C --> Q[Dengue question]
    C --> G[Greeting or other topic]
    C --> R[Case registration]
    Q --> V[(Chroma)]
    V --> A[Answer]
    G --> A
    R --> F[(CSV file)]
    F --> A
```

- **Dengue question:** finds the 5 most relevant passages and answers from them.
- **Greeting or other topic:** explains what the assistant can do.
- **Case registration:** extracts the name and age from the conversation, asks for whatever is missing and saves the case to a local CSV file.

### Indexing the figures

Plain text extraction misses the information in charts and images. With `--images`, each page that mentions a figure is rendered as an image and described by Gemini. The descriptions are indexed with the text, so the chatbot can answer questions about the figures too.

### Other details

- The text is split into 1,000-character chunks with a 200-character overlap.
- If a Gemini model fails, the next one in the list is tried.
- Conversations are saved in SQLite, and the model receives only the latest 10 messages.

## Getting started

You need Python 3.12+ and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your GEMINI_API_KEY
```

Index the PDF before the first run:

```bash
python -m src.rag.indexing --images   # leave out --images to index only the text
```

Then choose how to use it:

```bash
python -m src.chatbot   # chat in the terminal
python -m src.api       # API, with docs at http://localhost:8080/docs
```

In the terminal, `sair` exits, `limpar` clears the history and `nova` starts another conversation. The assistant's prompts are in Portuguese.

## API

```bash
curl -X POST http://localhost:8080/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "1", "message": "Quais são os sintomas da dengue?"}'
```

```json
{
  "session_id": "1",
  "answer": "..."
}
```

## Project structure

```
src/
├── chains/       # classifier and one chain per route
├── common/       # models, paths and display helpers
├── data/         # source PDF and local databases
├── memory/       # SQLite history and trimming
├── rag/          # indexing and vector store
├── api.py        # FastAPI app
└── chatbot.py    # main chain and terminal chat
```

## Limitations

- The API has no authentication, and registered cases are saved unencrypted. Use made-up data and run it locally only.
- Search uses only vector similarity on the latest message, so follow-up questions that depend on earlier messages may retrieve the wrong passages.
- There are no automated tests or answer quality evaluation yet.
