from fastmcp import FastMCP
from pathlib import Path
import json
import re
import threading
from datetime import datetime
from typing import Annotated
from pydantic import Field

mcp = FastMCP("SecondBrain")

NOTES_DIR = Path(__file__).parent / "notes"

_embed_model = None
_embed_model_lock = threading.Lock()

# {file_path_str: (mtime, note_dict)}
_notes_cache: dict[str, tuple[float, dict]] = {}

# {file_path_str: (mtime, embedding_array)}
_embed_cache: dict[str, tuple[float, object]] = {}


def _validate_category(category: str) -> str | None:
    if not re.match(r'^[a-zA-Z0-9_-]+$', category):
        return f"Invalid category '{category}'. Use only letters, numbers, hyphens, and underscores."
    return None


def _safe_filename(title: str) -> str:
    return re.sub(r'[^\w\s-]', '', title).strip().replace(' ', '_')


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        with _embed_model_lock:
            if _embed_model is None:
                from sentence_transformers import SentenceTransformer
                _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model


def _read_note(file: Path) -> dict | None:
    key = str(file)
    try:
        mtime = file.stat().st_mtime
    except OSError:
        return None

    cached = _notes_cache.get(key)
    if cached and cached[0] == mtime:
        return cached[1]

    try:
        note = json.loads(file.read_text())
        _notes_cache[key] = (mtime, note)
        return note
    except (json.JSONDecodeError, OSError):
        return None


def _evict_cache(file: Path) -> None:
    key = str(file)
    _notes_cache.pop(key, None)
    _embed_cache.pop(key, None)


# Warm up the model in background so the first semantic_search call is fast
threading.Thread(target=_get_embed_model, daemon=True).start()


# Tools

@mcp.tool(name="list_categories", description="List all available note categories with their note counts. Call this first to discover what categories exist.")
def list_categories() -> str:
    if not NOTES_DIR.exists():
        return "No notes directory found."

    categories = []
    for folder in sorted(NOTES_DIR.iterdir()):
        if folder.is_dir():
            count = len(list(folder.glob("*.json")))
            categories.append(f"- {folder.name} ({count} notes)")

    return "\n".join(categories) if categories else "No categories yet."


@mcp.tool(name="save_note", description="Save a new note. Use when user wants to remember something.")
def save_note(
    category: str = Field(description="Category for the note. Any name you like: projects, learnings, ideas, recipes, etc."),
    title: str = Field(description="Short title for the note."),
    content: str = Field(description="Full content of the note."),
    tags: Annotated[list[str], Field(description="Optional tags. Example: ['python', 'mcp', 'important']")] = []
) -> str:
    err = _validate_category(category)
    if err:
        return err

    folder = NOTES_DIR / category
    folder.mkdir(parents=True, exist_ok=True)

    note = {
        "title": title,
        "content": content,
        "tags": tags,
        "date": datetime.now().isoformat(),
    }

    file_path = folder / f"{_safe_filename(title)}.json"
    file_path.write_text(json.dumps(note, ensure_ascii=False, indent=2))
    _evict_cache(file_path)

    return f"Saved: '{title}' in '{category}'"


@mcp.tool(name="append_to_note", description="Add content to the end of an existing note without replacing it.")
def append_to_note(
    category: str = Field(description="Category of the note."),
    title: str = Field(description="Title of the note to append to."),
    content: str = Field(description="Content to add to the end of the note.")
) -> str:
    err = _validate_category(category)
    if err:
        return err

    file_path = NOTES_DIR / category / f"{_safe_filename(title)}.json"

    if not file_path.exists():
        return f"Note not found: {title}"

    note = _read_note(file_path)
    if note is None:
        return "Error reading note."

    note["content"] = note["content"].rstrip() + "\n\n" + content
    note["updated"] = datetime.now().isoformat()

    file_path.write_text(json.dumps(note, ensure_ascii=False, indent=2))
    _evict_cache(file_path)

    return f"Appended to: '{title}'"


@mcp.tool(name="list_notes", description="List all notes in a category, showing titles, dates, and tags.")
def list_notes(
    category: str = Field(description="Category name to list.")
) -> str:
    err = _validate_category(category)
    if err:
        return err

    folder = NOTES_DIR / category
    if not folder.exists():
        return f"No notes found in category '{category}'."

    files = list(folder.glob("*.json"))
    if not files:
        return f"No notes found in category '{category}'."

    notes = []
    for file in files:
        note = _read_note(file)
        if note is None:
            continue
        tags_str = f" [{', '.join(note['tags'])}]" if note.get("tags") else ""
        notes.append(f"- {note['title']} ({note['date'][:10]}){tags_str}")

    return "\n".join(notes) if notes else f"No readable notes in '{category}'."


@mcp.tool(name="get_note", description="Get full content of a specific note.")
def get_note(
    category: str = Field(description="Category of the note."),
    title: str = Field(description="Title of the note to retrieve.")
) -> str:
    err = _validate_category(category)
    if err:
        return err

    file_path = NOTES_DIR / category / f"{_safe_filename(title)}.json"

    if not file_path.exists():
        return f"Note not found: {title}"

    note = _read_note(file_path)
    if note is None:
        return "Error reading note."

    tags_str = f"\nTags: {', '.join(note['tags'])}" if note.get("tags") else ""
    updated_str = f"\nUpdated: {note['updated'][:10]}" if "updated" in note else ""

    return f"Title: {note['title']}\nDate: {note['date'][:10]}{updated_str}{tags_str}\n\n{note['content']}"


@mcp.tool(name="update_note", description="Replace the content of an existing note.")
def update_note(
    category: str = Field(description="Category of the note."),
    title: str = Field(description="Title of the note to update."),
    new_content: str = Field(description="New content to replace the old content."),
    tags: Annotated[list[str] | None, Field(description="Updated list of tags. Omit to keep existing tags.")] = None
) -> str:
    err = _validate_category(category)
    if err:
        return err

    file_path = NOTES_DIR / category / f"{_safe_filename(title)}.json"

    if not file_path.exists():
        return f"Note not found: {title}"

    note = _read_note(file_path)
    if note is None:
        return "Error reading note."

    note["content"] = new_content
    note["updated"] = datetime.now().isoformat()
    if tags is not None:
        note["tags"] = tags

    file_path.write_text(json.dumps(note, ensure_ascii=False, indent=2))
    _evict_cache(file_path)

    return f"Updated: '{title}'"


@mcp.tool(name="delete_note", description="Delete a note permanently.")
def delete_note(
    category: str = Field(description="Category of the note."),
    title: str = Field(description="Title of the note to delete.")
) -> str:
    err = _validate_category(category)
    if err:
        return err

    file_path = NOTES_DIR / category / f"{_safe_filename(title)}.json"

    if not file_path.exists():
        return f"Note not found: {title}"

    _evict_cache(file_path)
    file_path.unlink()

    return f"Deleted: '{title}'"


@mcp.tool(name="move_note", description="Move a note from one category to another.")
def move_note(
    title: str = Field(description="Title of the note to move."),
    from_category: str = Field(description="Current category."),
    to_category: str = Field(description="Target category.")
) -> str:
    for cat in (from_category, to_category):
        err = _validate_category(cat)
        if err:
            return err

    source = NOTES_DIR / from_category / f"{_safe_filename(title)}.json"

    if not source.exists():
        return f"Note not found: '{title}' in '{from_category}'"

    target_folder = NOTES_DIR / to_category
    target_folder.mkdir(parents=True, exist_ok=True)

    target = target_folder / f"{_safe_filename(title)}.json"
    _evict_cache(source)
    source.rename(target)

    return f"Moved: '{title}' from '{from_category}' to '{to_category}'"


@mcp.tool(name="search_notes", description="Search notes by keyword across all categories.")
def search_notes(
    query: str = Field(description="Keyword to search for.")
) -> str:
    results = []
    q = query.lower()

    for file in NOTES_DIR.rglob("*.json"):
        note = _read_note(file)
        if note is None:
            continue
        if q in note["content"].lower() or q in note["title"].lower():
            snippet = note["content"][:100] + ("..." if len(note["content"]) > 100 else "")
            results.append(f"[{file.parent.name}] {note['title']}: {snippet}")

    return "\n".join(results) if results else "Nothing found."


@mcp.tool(name="search_by_tag", description="Find all notes that have a specific tag.")
def search_by_tag(
    tag: str = Field(description="Tag to search for. Example: 'python' or 'important'")
) -> str:
    results = []
    t = tag.lower()

    for file in NOTES_DIR.rglob("*.json"):
        note = _read_note(file)
        if note is None:
            continue
        if t in [x.lower() for x in note.get("tags", [])]:
            tags_display = ", ".join(note["tags"])
            results.append(f"[{file.parent.name}] {note['title']} — tags: {tags_display}")

    return "\n".join(results) if results else f"No notes found with tag '{tag}'."


@mcp.tool(name="search_by_date", description="Find notes saved or updated within a date range.")
def search_by_date(
    from_date: str = Field(description="Start date in YYYY-MM-DD format."),
    to_date: Annotated[str, Field(description="End date in YYYY-MM-DD format. Leave empty to search a single day.")] = ""
) -> str:
    if not to_date:
        to_date = from_date

    results = []
    for file in NOTES_DIR.rglob("*.json"):
        note = _read_note(file)
        if note is None:
            continue

        note_date = note["date"][:10]
        updated_date = note.get("updated", "")[:10]

        if from_date <= note_date <= to_date or (updated_date and from_date <= updated_date <= to_date):
            results.append(f"[{file.parent.name}] {note['title']} (saved: {note_date})")

    return "\n".join(results) if results else f"No notes found between {from_date} and {to_date}."


@mcp.tool(
    name="semantic_search",
    description="Search notes by meaning, not just keywords. Finds conceptually related notes even without exact word matches. Model loads in the background on startup — usually ready by first call."
)
def semantic_search(
    query: str = Field(description="Describe what you're looking for naturally. Example: 'things I learned about databases'"),
    top_k: Annotated[int, Field(description="Number of results to return.")] = 5
) -> str:
    import numpy as np

    # Collect all notes and their current mtimes
    all_notes: list[tuple[Path, dict, float]] = []
    for file in NOTES_DIR.rglob("*.json"):
        note = _read_note(file)
        if note is None:
            continue
        try:
            mtime = file.stat().st_mtime
        except OSError:
            continue
        all_notes.append((file, note, mtime))

    if not all_notes:
        return "No notes found."

    model = _get_embed_model()

    # Batch encode only notes whose embedding is missing or stale
    stale = [
        (i, f"{n['title']} {n['content']}")
        for i, (file, n, mtime) in enumerate(all_notes)
        if str(file) not in _embed_cache or _embed_cache[str(file)][0] != mtime
    ]

    if stale:
        indices, texts = zip(*stale)
        new_embs = model.encode(list(texts), normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        for idx, emb in zip(indices, new_embs):
            file, _, mtime = all_notes[idx]
            _embed_cache[str(file)] = (mtime, emb)

    # Gather embeddings in order
    embeddings = [_embed_cache[str(file)][1] for file, _, _ in all_notes]
    note_embs = np.stack(embeddings)

    query_emb = model.encode([query], normalize_embeddings=True)
    scores = (note_embs @ query_emb.T).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for i in top_indices:
        file, note, _ = all_notes[i]
        snippet = note["content"][:100] + ("..." if len(note["content"]) > 100 else "")
        results.append(f"[score: {scores[i]:.2f}] [{file.parent.name}] {note['title']}: {snippet}")

    return "\n".join(results)


# Resources

@mcp.resource("notes://all", mime_type="application/json")
def list_all_notes() -> dict:
    all_notes = {}

    if not NOTES_DIR.exists():
        return {}

    for folder in sorted(NOTES_DIR.iterdir()):
        if not folder.is_dir():
            continue

        notes = []
        for file in folder.glob("*.json"):
            note = _read_note(file)
            if note is None:
                continue
            notes.append({
                "title": note["title"],
                "date": note["date"][:10],
                "tags": note.get("tags", []),
                "updated": note.get("updated", "")[:10],
            })

        all_notes[folder.name] = notes

    return all_notes


@mcp.resource("notes://category/{name}", mime_type="application/json")
def list_category_notes(name: str) -> list:
    folder = NOTES_DIR / name

    if not folder.exists():
        return []

    notes = []
    for file in folder.glob("*.json"):
        note = _read_note(file)
        if note is None:
            continue
        notes.append({
            "title": note["title"],
            "date": note["date"][:10],
            "tags": note.get("tags", []),
            "updated": note.get("updated", "")[:10],
        })

    return notes


@mcp.resource("notes://note/{category}/{title}", mime_type="text/plain")
def get_note_resource(category: str, title: str) -> str:
    file_path = NOTES_DIR / category / f"{_safe_filename(title)}.json"

    if not file_path.exists():
        return f"Note not found: {title}"

    note = _read_note(file_path)
    if note is None:
        return "Error reading note."

    updated = f"\nLast updated: {note['updated'][:10]}" if "updated" in note else ""
    tags_str = f"\nTags: {', '.join(note['tags'])}" if note.get("tags") else ""

    return f"Title: {note['title']}\nDate: {note['date'][:10]}{updated}{tags_str}\n\n{note['content']}"


# Prompts

@mcp.prompt(name="summarize", description="Summarize a specific note.")
def summarize_note(
    category: str = Field(description="Category of the note."),
    title: str = Field(description="Title of the note to summarize.")
) -> list:
    return [
        {
            "role": "user",
            "content": f"""\
                Please read and summarize this note:
                Category: {category}
                Title: {title}

                Instructions:
                - Use the get_note tool to read the note
                - Write a clear and concise summary
                - Highlight the most important points
                - Keep it under 5 bullet points
                """
        }
    ]


@mcp.prompt(name="daily-review", description="Review all notes from today.")
def daily_review() -> list:
    today = datetime.now().strftime("%Y-%m-%d")
    return [
        {
            "role": "user",
            "content": f"""
            Please do a daily review of my notes.

            Today's date: {today}

            Instructions:
            - Use list_categories to discover all categories
            - Use list_notes for each category
            - Use search_by_date with today's date to find recent notes
            - Give me a summary of what I learned and decided today
            - Suggest any connections between the notes
            """
        }
    ]


if __name__ == "__main__":
    mcp.run()
