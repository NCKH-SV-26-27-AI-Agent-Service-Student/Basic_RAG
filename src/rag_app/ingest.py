import argparse, glob, json, os, shutil, tempfile
from pathlib import Path
from .settings import Settings
from .embedder import create_retrieval_embedder
from .index_store import VectorIndex
from src.chunking.md_chunker import MarkdownChunker, ChunkerConfig


def build_index(
    input_dir: Path,
    settings: Settings,
    embedder=None,
    target: Path | None = None,
    glob_pattern: str = "**/*.md",
    skip_bad_files: bool = False,
    embed_with_heading: bool | None = None,
):
    files = sorted(Path(input_dir).glob(glob_pattern))
    if not files:
        raise ValueError("input directory contains no Markdown files")
    embedder = embedder or create_retrieval_embedder(settings)
    chunker = MarkdownChunker(
        ChunkerConfig(
            min_length=settings.chunk_min_tokens,
            max_length=settings.chunk_max_tokens,
            embedding_model=settings.chunker_embedding_model,
            embedding_device=settings.embedding_device,
            embedding_batch_size=settings.embedding_batch_size,
        ),
        embedder=embedder
        if settings.embedding_provider == "openai_compatible"
        else None,
    )
    chunks = []
    document_ids_by_file = {}
    doc_paths = {}
    for file_path in files:
        try:
            part = chunker.chunk_file(file_path)
        except Exception:
            if not skip_bad_files:
                raise
            continue
        document_ids_by_file[file_path.name] = {chunk.document_id for chunk in part}
        for document_id in {chunk.document_id for chunk in part}:
            if document_id in doc_paths:
                raise ValueError(
                    f"Duplicate document_id {document_id}: {doc_paths[document_id]} and {file_path}"
                )
            doc_paths[document_id] = file_path
        chunks.extend(part)
    index = VectorIndex.build(
        chunks,
        embedder,
        embed_with_heading=(
            settings.embed_with_heading
            if embed_with_heading is None
            else embed_with_heading
        ),
    )
    target = Path(target or settings.index_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(dir=target.parent))
    try:
        index.save(temporary)
        if target.exists():
            shutil.rmtree(target)
        os.replace(temporary, target)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    stored_index = VectorIndex.load(target, expected_embedder_name=embedder.name)
    return stored_index, files, chunks, document_ids_by_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--index-dir")
    p.add_argument("--glob", default="**/*.md")
    p.add_argument(
        "--embed-with-heading", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--skip-bad-files", action="store_true")
    a = p.parse_args()
    s = Settings()
    index, files, chunks, _ = build_index(
        Path(a.input),
        s,
        target=Path(a.index_dir) if a.index_dir else None,
        glob_pattern=a.glob,
        skip_bad_files=a.skip_bad_files,
        embed_with_heading=a.embed_with_heading,
    )
    ns = sorted(c.n_tokens for c in chunks)
    print(
        json.dumps(
            {
                "files": len(files),
                "chunks": len(chunks),
                "tokens": {
                    "min": ns[0] if ns else 0,
                    "median": ns[len(ns) // 2] if ns else 0,
                    "max": ns[-1] if ns else 0,
                },
                "undersized": sum(n < s.chunk_min_tokens for n in ns),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
