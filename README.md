# Baseline RAG

Baseline RAG cho tài liệu Markdown. Chunking dùng nguyên trạng `src/chunking/md_chunker`; mô tả phương pháp và thư viện nằm trong [docs/RAG_METHODS.md](docs/RAG_METHODS.md). Hướng dẫn kết nối API LLM/embedding nằm trong [docs/LLM_APIS.md](docs/LLM_APIS.md); hướng dẫn chuyển đổi local/API LLM nằm trong [docs/SWITCH_LOCAL_API_LLM.md](docs/SWITCH_LOCAL_API_LLM.md).

## Cài đặt

```bash
python -m pip install -r requirements.txt
```

## Ingest và chạy

```bash
python -m src.rag_app.ingest --input ./docs_md --index-dir data/index
uvicorn src.api.main:app --port 8000
```

Lệnh trên chạy từ thư mục gốc của project. Nếu gọi `uvicorn` từ thư mục khác, hãy đặt `PYTHONPATH` tới thư mục project.

Cấu hình qua biến `RAG_` hoặc `.env` (xem [.env.example](.env.example)). Prompt generate hiện yêu cầu trả lời bằng tiếng Việt. Nếu `RAG_LLM_BASE_URL` và `RAG_LLM_MODEL` không được thiết lập, query trả retrieval-only. Ví dụ Ollama: base URL `http://localhost:11434/v1`, model là tên model đã cài. Embedding mặc định chạy local; có thể đổi sang API tương thích OpenAI bằng `RAG_EMBEDDING_PROVIDER=openai_compatible` và các biến `RAG_EMBEDDING_MODEL`, `RAG_EMBEDDING_BASE_URL`, `RAG_EMBEDDING_API_KEY`. Xem [docs/PIPELINE.md](docs/PIPELINE.md) để biết pipeline hiện tại và [docs/API.md](docs/API.md) cho đặc tả API. Thiết kế nâng cấp retrieval (hybrid BM25 + dense, cửa sổ ngữ cảnh, rerank) nằm trong [docs/HYBRID_RERANK.md](docs/HYBRID_RERANK.md); spec triển khai theo từng bước nằm trong [docs/specs/hybrid_rerank/](docs/specs/hybrid_rerank/README.md).

API upload nhận một tài liệu Markdown, lưu vào `resource_docs/`, chunk và rebuild index ngay trong request. Tài liệu có thể được query ngay sau khi API trả về thành công:

```bash
curl -X POST http://localhost:8000/v1/documents/upload \
	-F 'file=@./docs_md/policy.md'
```

Response gồm `filename`, `document_id`, `n_chunks` của tài liệu vừa upload và `n_documents` trong toàn bộ thư mục tài liệu. Mặc định file upload tối đa 10 MiB; thay đổi bằng `RAG_MAX_UPLOAD_BYTES`. Thư mục lưu tài liệu thay đổi bằng `RAG_RESOURCE_DOCS_DIR`. Chỉ file có phần mở rộng `.md` được chấp nhận. Upload chạy tuần tự trong một process, vì vậy baseline nên chạy một worker.

Index được rebuild toàn bộ khi ingest. Chunk, embedding và metadata được lưu persistent trong ChromaDB dưới `RAG_INDEX_DIR` (mặc định `data/index`). Chạy một worker để tránh nạp model/index nhiều lần. API không có authentication. Prompt chỉ giảm, không loại trừ hoàn toàn prompt injection từ nội dung tài liệu.

Tài liệu không có YAML frontmatter vẫn được ingest. Chunker tự tạo metadata dự phòng từ tên/path file, tiêu đề và heading Markdown, hash nội dung, số dòng và kích thước; `doc_id` ưu tiên stem của tên file.

## Docker

```bash
docker build -t basic-rag .
docker run --rm -v "$PWD/docs_md:/input:ro" -v "$PWD/data/index:/app/data/index" basic-rag python -m src.rag_app.ingest --input /input
docker run --rm -p 8000:8000 --env-file .env -v "$PWD/data/index:/app/data/index" basic-rag
```

Lệnh đầu tiên ingest tài liệu vào volume index. Lệnh thứ hai chạy API; model embedding của `sentence-transformers` sẽ được tải khi cần thiết trong lần chạy đầu tiên.
