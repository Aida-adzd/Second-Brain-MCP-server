# Second Brain MCP Server

A personal knowledge management server built with [FastMCP](https://github.com/jlowin/fastmcp). Connect it to Claude Desktop (or any MCP client) to save, search, and retrieve notes directly from your AI conversations.

## Features

- **Save & organize** notes into categories (projects, learnings, ideas, recipes — anything)
- **Keyword search** across all notes
- **Tag search** to find notes by label
- **Date search** to review notes from a specific day or range
- **Semantic search** — finds conceptually related notes even without exact word matches (powered by `sentence-transformers`)
- **Append** to existing notes without overwriting
- **Move** notes between categories
- **MCP Prompts** for daily review and note summarization
- **Fast repeated calls** — notes and embeddings are cached in memory; only changed files are re-read or re-encoded

## Tools Exposed

| Tool                | Description                                             |
| ------------------- | ------------------------------------------------------- |
| `save_note`       | Save a new note with category, title, content, and tags |
| `get_note`        | Read a specific note                                    |
| `list_notes`      | List all notes in a category                            |
| `list_categories` | Show all categories with note counts                    |
| `update_note`     | Replace note content                                    |
| `append_to_note`  | Add content to an existing note                         |
| `delete_note`     | Permanently delete a note                               |
| `move_note`       | Move a note to a different category                     |
| `search_notes`    | Keyword search across all notes                         |
| `search_by_tag`   | Find notes by tag                                       |
| `search_by_date`  | Find notes saved within a date range                    |
| `semantic_search` | Find notes by meaning using embeddings                  |

## Installation

```bash
git clone https://github.com/Aida-adzd/Second-Brain-MCP-server.git
cd second-brain-mcp
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note:** The `all-MiniLM-L6-v2` model (~80MB) is downloaded on first use and loads automatically in the background when the server starts, so it's ready by the time you make your first `semantic_search` call.

## Connecting to Claude Desktop

Add this to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "second-brain": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["/absolute/path/to/server.py"]
    }
  }
}
```

Config file location:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

Then restart Claude Desktop. You should see the Second Brain tools available.

## Usage Examples

Once connected, just talk to Claude:

- *"Save a note in learnings: today I understood how MCP resources work"*
- *"What did I save yesterday?"*
- *"Search my notes for anything about Python async"*
- *"Do a daily review of my notes"*

## Performance

| What            | How                                                                                                                    |
| --------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Model warmup    | Loaded in a background thread on server start — ready before first call                                               |
| Notes cache     | Each JSON file is read once and cached by`mtime`; re-read only when the file changes                                 |
| Embedding cache | Embeddings are cached per file by`mtime`; only new or modified notes are re-encoded on each `semantic_search` call |
| Thread safety   | Model loading uses double-checked locking so parallel calls can't trigger a double-load                                |

## Stack

- **Python 3.11+**
- **FastMCP** — MCP server framework
- **sentence-transformers** — semantic search embeddings (`all-MiniLM-L6-v2`)
- **NumPy** — cosine similarity scoring
