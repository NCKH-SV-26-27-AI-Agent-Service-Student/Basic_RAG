# Markdown GraphRAG Chunker

Python 3.10+ chunker for Markdown with ATX header hierarchy and JSONL output.

## Install and run

```bash
pip install -r requirements.txt
python example.py
```

Use `MarkdownChunker(ChunkerConfig(min_length=50, max_length=500, embedding_model="..."))` to set token thresholds and the multilingual embedding model. Thresholds count `cl100k_base` tokens; Vietnamese text often consumes more tokens than English. Semantic embedding is lazy loaded only when a section exceeds `max_length`.

Offsets are character positions in normalized body text after frontmatter removal. Frontmatter `doc_id` is used when present; otherwise file chunks use the file stem and in-memory text uses SHA-1(body)[:12]. Chunk UUIDs use UUID5 for repeatable IDs. Small spans merge only with adjacent siblings or an adjacent parent intro and child; top-level sibling merging can be disabled with `allow_merge_top_level_siblings=False`. Only ATX headings are parsed; Setext headings are outside scope. Display `heading_path` joins titles with `/`; `metadata_extra.heading_path_list` preserves the unambiguous source list.
