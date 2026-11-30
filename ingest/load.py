"""
ingest/load.py  —  Stage 1: RAW LOAD (Pipeline A, step 1)

Reads every .md file in data/corpus/ and stores it UNCHANGED in the `documents` table — the raw
truth, so chunking/embedding can always be redone later.

Production behavior:
  - change detection: a SHA-256 content hash per file; unchanged files are skipped
  - each file is loaded ON ITS OWN through the dead-letter queue (dlq.safe_process): a file that
    fails goes to `dead_letter` and the run keeps going
  - each file commits in its own transaction, so one failure never rolls back the others
  - the corpus README is skipped (it describes the corpus; it isn't a document to answer from)
  - after the run, documents that no longer exist at the source are deleted (sync.reconcile),
    which also removes their chunks

Run (from the project root):
  .venv\\Scripts\\python.exe ingest\\load.py --dry-run   # READ-ONLY: shows what would change
  .venv\\Scripts\\python.exe ingest\\load.py             # writes
"""
import hashlib
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # so `import dlq, sync` works

load_dotenv(".env.local")
conn_str = os.environ["DATABASE_URL"]

CORPUS_DIR = Path("data/corpus")
SKIP = {"README.md"}                  # describes the corpus; not a document to answer from


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_file(path: Path) -> str:
    # errors="replace": a weird byte becomes a placeholder instead of crashing the run
    return path.read_text(encoding="utf-8", errors="replace")


def upsert(doc_id: str, path: Path) -> None:
    """Load ONE file in its own transaction (idempotent UPSERT)."""
    raw_text = read_file(path)
    with psycopg.connect(conn_str) as conn:
        with conn.cursor() as cur:
            # %s placeholders are filled by psycopg SAFELY — never string-format SQL yourself.
            cur.execute(
                """
                INSERT INTO documents (doc_id, source, raw_text, content_hash)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE
                    SET raw_text     = EXCLUDED.raw_text,
                        source       = EXCLUDED.source,
                        content_hash = EXCLUDED.content_hash,
                        loaded_at    = now();
                """,
                (doc_id, path.as_posix(), raw_text, content_hash(raw_text)),
            )


def main(dry_run: bool) -> None:
    files = sorted(f for f in CORPUS_DIR.glob("*.md") if f.name not in SKIP)
    seen = [f.name for f in files]                          # stable id = the (unique) filename

    with psycopg.connect(conn_str) as conn:                 # read what's already stored
        with conn.cursor() as cur:
            cur.execute("SELECT doc_id, content_hash FROM documents")
            stored = dict(cur.fetchall())

    changed = [(f.name, f) for f in files if stored.get(f.name) != content_hash(read_file(f))]
    gone = sorted(set(stored) - set(seen))                  # in the index, but no longer at the source

    print(f"Found {len(files)} documents in {CORPUS_DIR} (skipped by name: {', '.join(sorted(SKIP))}).")
    print(f"  new or changed: {len(changed)} | unchanged: {len(files) - len(changed)} | "
          f"removed at source: {len(gone)}")

    if dry_run:
        for doc_id, _ in changed:
            print("  would load:  ", doc_id)
        for doc_id in gone:
            print("  would delete:", doc_id)
        print("Dry run — nothing was written.")
        return

    import dlq                                              # dead-letter queue: per-file isolation
    import sync                                             # delete propagation
    ok, failed = dlq.safe_process(changed, upsert)
    deleted = sync.reconcile(seen)                          # empty corpus = treated as failure, deletes nothing
    print(f"Loaded {ok} documents, {len(failed)} failed (see dead_letter), "
          f"deleted {len(deleted)} removed at source.")
    if changed or deleted:
        print("Next: run ingest\\chunk.py to re-index the changed documents.")


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
