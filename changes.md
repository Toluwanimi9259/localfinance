# Changes: feature/pydantic-ai

This branch focuses on modernizing the dependency management and refactoring the core AI logic to use the Pydantic AI framework.

## 🚀 Key Improvements

### 1. Pydantic AI Integration (v0.0.41)
- **Refactored `ai_service.py`**: Completely replaced the hand-rolled `while True` agentic loop with a robust `pydantic_ai.Agent`.
- **Async Execution**: Fully refactored the chat logic to be asynchronous, resolving event loop conflicts with FastAPI.
- **Structured Tooling**: All 28 financial analysis tools are now officially registered as `@agent.tool_plain` decorators, providing better validation and schema exposure to the LLM.
- **Improved History Management**: Implemented reliable conversion between FastAPI dict-based history and Pydantic AI's internal `ModelMessage` format, adapted for v0.0.41 schema (`content` vs `text`).

### 2. Multi-Provider Support
- **Added OpenRouter**: Users can now use cloud-based models (like Gemini 2.0 Flash) via OpenRouter.
- **Provider Abstraction**: Unified the provider selection logic for `ollama`, `lmstudio`, and `openrouter` using `OpenAIModel`.

### 3. Modern Tooling & Performance
- **Migration to `uv`**: Replaced legacy `pip` with `uv` for significantly faster and more reliable dependency resolution.
- **Standardized Environments**: Switched to `.venv/` for local development.

### 4. Configuration & Deployment
- **Port Change**: The application now runs on port **1578** by default (previously 8000/8001).
- **Environment Updates**: Added `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` configuration options to `.env.example`.
- **Dockerfile Updates**: Integrated `uv` into the build process for optimized dependency installation. 

## 🛠 File-specific Changes

- **`ai_service.py`**: Full rewrite (Agent, tools, history conversion, async refactor).
- **`main.py`**: Updated `/chat` endpoint to `await` the AI service; changed port to 1578.
- **`vdb.py`**: Minor adjustments for environment variable consistency across environments.
- **`.env.example`**: Added OpenRouter variables.
- **`Dockerfile` / `docker-compose.yml`**: Added `uv` support and updated port mappings.
- **`pyproject.toml` / `uv.lock`**: New project manifest files managing all dependencies.
- **`README.md`**: Updated with latest architecture and instructions.
