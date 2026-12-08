# Baseline RAG API

Base URL: `http://localhost:8000`; JSON (`Content-Type: application/json`); no authentication. `POST /v1/rag/query` truy xuất nguồn và tùy chọn sinh câu trả lời.

Tài liệu này mô tả API **hiện tại** (dense retrieval). Những thay đổi dự kiến cho hybrid search, cửa sổ ngữ cảnh và rerank đều chỉ thêm field, xem [specs/hybrid_rerank/04_TICH_HOP_API.md](specs/hybrid_rerank/04_TICH_HOP_API.md).

## POST /v1/rag/query

| Field | Type | Default | Ràng buộc / ý nghĩa |
|---|---|---:|---|
| `query` | string | required | 1–2000 ký tự, không được rỗng sau strip |
| `top_k` | integer | 5 | 1–20 |
| `document_ids` | string[] hoặc null | null | Tối đa 50 mã tài liệu |
| `min_score` | number hoặc null | null | Cosine trong [-1, 1] |
| `expand_neighbors` | integer | 0 | 0–2 chunk mỗi phía |
| `generate` | boolean | true | Sinh câu trả lời nếu LLM sẵn sàng |
| `include_context_text` | boolean | true | Có trả nội dung chunk trong sources |

Response gồm `request_id`, `query`, `answer`, `answer_status`, `cited_ranks`, `sources`, `warnings`, `embedding_model`, `llm_model`, `timing_ms`. `answer_status` là `answered`, `no_context` hoặc `retrieval_only`. `cited_ranks` trỏ tới `sources[].rank`; `role` là `hit` hoặc chunk `neighbor`. Source có chunk id, document id, heading, token count và offsets. Offset tính trên body đã chuẩn hóa sau frontmatter. `timing_ms` chứa thời gian retrieval, generate (có thể null) và tổng thời gian.

Header `X-Request-ID` được nhận tùy chọn và luôn trả về; nếu thiếu server tạo UUID.

## POST /v1/documents/upload

Upload một tài liệu Markdown dạng `multipart/form-data` với field `file`. Server lưu file vào `RAG_RESOURCE_DOCS_DIR` (mặc định `resource_docs/`), chunk toàn bộ thư mục và rebuild index trước khi trả response. Tài liệu mới có thể query ngay sau response `201`.

```bash
curl -X POST http://localhost:8000/v1/documents/upload \
	-F 'file=@./docs_md/policy.md'
```

Response:

```json
{"filename":"policy.md","document_id":"policy","n_chunks":3,"n_documents":1}
```

Tên file được lấy về basename để ngăn path traversal; chỉ `.md` và file không rỗng được chấp nhận. Kích thước tối đa mặc định là 10 MiB, cấu hình bằng `RAG_MAX_UPLOAD_BYTES`.

| HTTP | Điều kiện | Body lỗi |
|---|---|---|
| 201 | Upload, chunk và rebuild index thành công | – |
| 400 | Không phải Markdown hoặc file rỗng | `{"detail": "..."}` |
| 413 | Vượt giới hạn kích thước | `{"detail": "..."}` |
| 500 | Chunking hoặc rebuild index thất bại | `{"error": {"code": "internal_error", ...}}` |

Lỗi 400/413 của upload hiện dùng định dạng mặc định `{"detail": ...}` của FastAPI, chưa theo chuẩn `error.code` ở dưới. Hai lỗi này sẽ được thống nhất ở [bước 4](specs/hybrid_rerank/04_TICH_HOP_API.md#45-định-dạng-lỗi-của-upload).

| HTTP | `error.code` | Điều kiện |
|---|---|---|
| 422 | `invalid_request` | Body sai schema |
| 503 | `index_not_ready` | Index chưa sẵn sàng |
| 502 | `llm_unavailable` | Backend LLM lỗi |
| 504 | `llm_timeout` | LLM timeout |
| 500 | `internal_error` | Lỗi nội bộ |

Ví dụ lỗi: `{"error":{"code":"invalid_request","message":"Invalid request body","request_id":"…"}}`.

### Ví dụ request / response

```bash
curl -X POST http://localhost:8000/v1/rag/query -H 'Content-Type: application/json' -d @docs/examples/query_request.json
```

[Request](examples/query_request.json) và [response](examples/query_response.json) là fixture schema retrieval-only; response mẫu không có sources khi index rỗng, không đại diện cho kết quả của một corpus cụ thể.

```json
{"query":"Summarize the policy","generate":false}
```

```json
{"query":"Summarize the policy","document_ids":["policy"],"expand_neighbors":1,"generate":false}
```

```json
{"error":{"code":"invalid_request","message":"Invalid request body","request_id":"example-request"}}
```

## GET /healthz

Trả `{"status":"ok","index_loaded":true,"n_chunks":10,"llm_configured":false}`; các giá trị phụ thuộc tiến trình.

## Vận hành

Cài `pip install -r requirements.txt`, ingest bằng `python -m src.rag_app.ingest --input ./docs_md`, chạy `uvicorn src.api.main:app --port 8000`. Các biến chính: `RAG_RESOURCE_DOCS_DIR`, `RAG_MAX_UPLOAD_BYTES`, `RAG_INDEX_DIR`, `RAG_RETRIEVAL_EMBEDDING_MODEL`, `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL`, `RAG_LLM_API_KEY`. Query tối đa 2000 ký tự, top_k tối đa 20. Baseline nên chạy một worker.
