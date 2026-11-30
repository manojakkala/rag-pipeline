"""
ingest/chunk.py  —  STRUCTURE-AWARE chunking + embedding, done SAFELY on a live database.

For each document it:
  1. strips the YAML frontmatter block (keeps its `title:` to label chunks)
  2. removes Liquid template noise ( {% ... %} and {{ ... }} )
  3. splits on Markdown headings (#, ##, ...) into sections
  4. keeps fenced ``` code blocks whole (never splits inside one)
  5. prepends the heading path ("Secrets > About secrets:") to every chunk
Sections bigger than MAX_CHARS are packed by paragraph; an oversized paragraph is split on
SENTENCE boundaries (never mid-word).

Production behavior (why this file also embeds):
  - only documents whose chunks would CHANGE are touched — unchanged documents are skipped, so a
    1-line edit re-embeds ~1 document, not the whole corpus
  - embeddings are computed FIRST, then old chunks are swapped for new ones in ONE transaction per
    document — so live search never sees a chunk with an empty embedding
  - if anything changed, the semantic cache is cleared (cached answers may now be stale)

Run (from the project root):
  .venv\\Scripts\\python.exe ingest\\chunk.py --dry-run   # READ-ONLY: shows what would change
  .venv\\Scripts\\python.exe ingest\\chunk.py             # writes
"""
import os
import re
import sys

import psycopg
from dotenv import load_dotenv

load_dotenv(".env.local")
conn_str = os.environ["DATABASE_URL"]

MAX_CHARS = 1500
EMBED_MODEL = "BAAI/bge-small-en-v1.5"        # MUST match the query side (query/retrieve.py)

FRONTMATTER = re.compile(r"^---\n.*?\n---\n", re.DOTALL)        # the ---...--- block at the top
LIQUID = re.compile(r"\{%.*?%\}|\{\{.*?\}\}", re.DOTALL)         # {% ... %} and {{ ... }}
TITLE = re.compile(r"^title:\s*['\"]?(.+?)['\"]?\s*$", re.MULTILINE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def get_title(raw: str) -> str | None:
    m = TITLE.search(raw)
    return m.group(1).strip() if m else None


def clean(raw: str) -> str:
    raw = FRONTMATTER.sub("", raw, count=1)   # drop the frontmatter block
    raw = LIQUID.sub("", raw)                  # drop the template tags
    return raw


def segments(body: str) -> list[str]:
    """Break a section body into paragraphs, but keep fenced code blocks whole."""
    parts = re.split(r"(```.*?```)", body, flags=re.DOTALL)
    segs = []
    for p in parts:
        if p.startswith("```"):
            segs.append(p.strip())                 # a whole code block = one atomic segment
        else:
            segs += [para.strip() for para in p.split("\n\n") if para.strip()]
    return segs


def split_long(text: str, max_chars: int) -> list[str]:
    """Split an oversized paragraph on sentence boundaries. A single sentence longer than the
    limit is cut at the last space before it (a word boundary), never mid-word."""
    out, cur = [], ""
    for sentence in SENTENCE_END.split(text):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars       # no space at all: hard cut is the only option
            if cur:
                out.append(cur); cur = ""
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        if len(cur) + len(sentence) + 1 <= max_chars:
            cur = (cur + " " + sentence).strip()
        else:
            if cur:
                out.append(cur)
            cur = sentence
    if cur:
        out.append(cur)
    return out


def pack(segs: list[str], max_chars: int) -> list[str]:
    """Greedily combine segments up to max_chars; never split a code block."""
    chunks, cur = [], ""
    for seg in segs:
        if len(seg) > max_chars and not seg.startswith("```"):
            if cur:
                chunks.append(cur); cur = ""
            chunks.extend(split_long(seg, max_chars))      # sentence-aware, not mid-word
        elif len(cur) + len(seg) + 2 <= max_chars:
            cur = (cur + "\n\n" + seg).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = seg                                     # fits alone, or oversized code kept whole
    if cur:
        chunks.append(cur)
    return chunks


def chunk_document(doc_id: str, raw: str) -> list[str]:
    title = get_title(raw) or doc_id
    text = clean(raw)

    # Walk lines, tracking code-fence state so a '#' inside code isn't seen as a heading.
    sections, cur_heading, cur_lines, in_code = [], "", [], False
    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
            cur_lines.append(line)
        elif not in_code and re.match(r"^#{1,6}\s+", line):
            if cur_lines:
                sections.append((cur_heading, "\n".join(cur_lines)))
            cur_heading, cur_lines = line.lstrip("#").strip(), []
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_heading, "\n".join(cur_lines)))

    out = []
    for heading, body in sections:
        body = body.strip()
        if not body:
            continue
        label = f"{title} > {heading}" if heading else title
        for piece in pack(segments(body), MAX_CHARS):
            out.append(f"{label}:\n{piece}")        # prepend the heading path for context
    return out


def main(dry_run: bool) -> None:
    with psycopg.connect(conn_str) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_id, raw_text FROM documents ORDER BY doc_id")
            docs = cur.fetchall()
            cur.execute("SELECT doc_id, text FROM chunks ORDER BY doc_id, chunk_index")
            existing = {}
            for doc_id, text in cur.fetchall():
                existing.setdefault(doc_id, []).append(text)

    # Change detection at the CHUNK level: re-index a document only if its chunks would differ.
    todo = [(doc_id, new) for doc_id, raw in docs
            if (new := chunk_document(doc_id, raw)) != existing.get(doc_id, [])]
    print(f"{len(docs)} documents | {len(docs) - len(todo)} unchanged (skipped) | {len(todo)} to re-index")

    if dry_run:
        for doc_id, new in todo:
            print(f"  would re-index: {doc_id}  ({len(existing.get(doc_id, []))} -> {len(new)} chunks)")
        print("Dry run — nothing was written.")
        return
    if not todo:
        print("Nothing to do.")
        return

    from fastembed import TextEmbedding
    from pgvector.psycopg import register_vector
    model = TextEmbedding(model_name=EMBED_MODEL)

    total = 0
    for doc_id, new in todo:
        vectors = list(model.embed(new)) if new else []      # 1) embed FIRST, outside any transaction
        with psycopg.connect(conn_str) as conn:              # 2) swap old -> new in ONE transaction:
            register_vector(conn)                            #    readers see the old chunks or the new
            with conn.cursor() as cur:                       #    ones — never empty embeddings
                cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
                for idx, (text, vec) in enumerate(zip(new, vectors)):
                    cur.execute(
                        "INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, n_chars, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s)",
                        (f"{doc_id}::{idx}", doc_id, idx, text, len(text), vec),
                    )
        total += len(new)

    with psycopg.connect(conn_str) as conn:                  # 3) cached answers may now be stale
        with conn.cursor() as cur:
            cur.execute("DELETE FROM qa_cache")
    print(f"Re-indexed {len(todo)} documents ({total} chunks, embedded). Semantic cache cleared.")


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
