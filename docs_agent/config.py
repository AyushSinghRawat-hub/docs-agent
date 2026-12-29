"""Settings shared by all parts of docs-agent."""

import os
from pathlib import Path

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "docs-agent-qwen"  # built from the Modelfile
EMBEDDING_MODEL = "nomic-embed-text"

# Set DOCS_AGENT_DOCUMENTS to use another folder, such as "samples". Each folder name has its own index.
DOCUMENTS_DIR = Path(os.environ.get("DOCS_AGENT_DOCUMENTS", "documents"))
INDEX_DIR = Path("index") / DOCUMENTS_DIR.resolve().name
PIECES_FILE = INDEX_DIR / "pieces.json"

# A piece is what the search returns. Small pieces are precise, large ones keep more context.
MAX_PIECE_CHARS = 1200

VECTORS_FILE = INDEX_DIR / "vectors.npz"
RESULTS_BY_MEANING = 4
RESULTS_BY_KEYWORD = 2

# Each step is one model reply. The limit stops the agent if it goes round in circles.
MAX_STEPS = 6

# More search results than this don't fit into the memory of the chat model (num_ctx in the Modelfile).
MAX_SEARCHES = 3
