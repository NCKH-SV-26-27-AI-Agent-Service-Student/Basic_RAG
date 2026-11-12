from pathlib import Path

from md_chunker import MarkdownChunker
from md_chunker.io_utils import write_jsonl


if __name__ == "__main__":
    fixture = Path(__file__).parent / "tests" / "fixtures" / "sample.md"
    chunks = MarkdownChunker().chunk_file(fixture)
    print(f"Chunks: {len(chunks)}")
    print("short_id | heading_path | n_tokens | start-end")
    for chunk in chunks:
        print(f"{chunk.short_id} | {chunk.heading_path} | {chunk.n_tokens} | {chunk.start_offset}-{chunk.end_offset}")
    write_jsonl(chunks, Path(__file__).parent / "out.jsonl")
