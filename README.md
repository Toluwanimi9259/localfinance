# LocalFinance Assistant

An AI-powered, privacy-first personal finance assistant that analyzes your bank statements locally (or via cloud providers).

<img width="1600" height="900" alt="Dashboard" src="https://github.com/user-attachments/assets/e7aad0c5-d2af-4514-8550-63790a10f13c" />

<img width="1600" height="900" alt="Chat UI" src="https://github.com/user-attachments/assets/b30b4678-42e4-4bf4-b309-52d17d212a0b" />

## 🌟 Overview

LocalFinance is a personal finance tool that lets you interact with your financial data using natural language. It processes your bank statements (CSV/PDF) locally, stores them in a vector database, and uses a **Pydantic AI** agent to provide insights, detect trends, and answer questions.

## ✨ Features

- **Pydantic AI Agent**: Uses a robust, asynchronous agentic framework for superior tool-calling and reasoning.
- **Multi-Provider Support**: Choose between local (**Ollama**, **LM Studio**) or cloud (**OpenRouter**) models.
- **Automated Statement Parsing**: Support for uploading and extracting transactions from **PDF** and **CSV** statements.
- **Semantic Financial Search**: Ask questions in plain English (e.g., *"How much did I spend at Amazon in 2025?"*).
- **AI Tool-Calling**: 28+ specialized tools for calculations, anomaly detection, and period comparisons.
- **Privacy-First**: Optimized for running with local LLM providers.
- **Vector Search**: Uses **Qdrant** for fast, relevant transaction retrieval.

## 🛠 Tech Stack

- **Framework**: [Pydantic AI (v0.0.41)](https://ai.pydantic.dev/)
- **Backend**: FastAPI (Python) - Fully Asynchronous
- **Dependency Management**: [uv](https://github.com/astral-sh/uv)
- **Vector Database**: Qdrant
- **LLM Engine**: Ollama / LM Studio / OpenRouter
- **Frontend**: Minimalistic HTML/JS with CSS

## 🚀 Getting Started

### Prerequisites

1.  **Docker Desktop**: For running the vector database.
2.  **Ollama**: (Recommended for local) For running local models.
3.  **uv**: For local Python environment management.

---

### 1. Model Setup

#### Local (Ollama)
```bash
ollama pull granite4:latest
ollama pull nomic-embed-text-v2-moe
```

#### Cloud (OpenRouter)
Set your `OPENROUTER_API_KEY` in the `.env` file. (Recommended Model: `google/gemini-2.0-flash-lite-001`)

---

### 2. Configuration

Copy the example environment file and adjust your settings:

```bash
cp .env.example .env
```

---

### 3. Running with Docker

Build and start the entire stack:

```bash
docker compose up --build -d
```
The app runs on **[http://localhost:1578](http://localhost:1578)**.

---

### 4. Running Locally (Development)

1.  **Start Qdrant**:
    ```bash
    docker compose up qdrant -d
    ```
2.  **Install Dependencies**:
    ```bash
    uv sync
    ```
3.  **Run the Server**:
    ```bash
    uv run python main.py
    ```
The server will start on **[http://localhost:1578](http://localhost:1578)**.

## ⚙️ Environment Variables

| Variable | Description | Default |
| :--- | :--- | :--- |
| `AI_PROVIDER` | `ollama`, `lmstudio`, or `openrouter` | `ollama` |
| `OLLAMA_MODEL` | Local chat model | `granite4:latest` |
| `OPENROUTER_API_KEY`| Required for OpenRouter | `""` |
| `OPENROUTER_MODEL` | Model string for OpenRouter | `google/gemini-2.0-flash-lite-001` |
| `EMBEDDING_PROVIDER` | Provider for vector embeddings (`ollama` / `lmstudio`) | `ollama` |
| `QDRANT_HOST` | Hostname for Qdrant | `localhost` |

## 📜 License

MIT License. See `LICENSE` for details.
