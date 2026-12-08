# Bước 4. Tích hợp API, vận hành và tài liệu API

**Phụ thuộc:** bước 3. **Thiết kế:** [HYBRID_RERANK.md, phần 4](../../HYBRID_RERANK.md#phần-4-tích-hợp-và-thay-đổi-api). **API công khai:** chỉ thêm field. Client cũ vẫn chạy mà không phải sửa.

## Mục tiêu

Cho phép điều khiển retrieval theo từng request, trả đủ thông tin để debug và đánh giá (điểm từng nhánh, chunk trong cửa sổ, thời gian rerank), và đưa định dạng lỗi của upload về cùng chuẩn với phần còn lại của API.

## 4.1 `QueryRequest`

| Field | Thay đổi | Kiểu, mặc định | Ràng buộc |
|---|---|---|---|
| `top_k` | Giữ; nghĩa là **số cửa sổ** tối đa | int, 5 | 1–20 |
| `expand_neighbors` | Mặc định đổi `0` → `null` (= `RAG_EXPAND_NEIGHBORS`) | int \| null | 0–2 |
| `min_score` | Giữ; chỉ lọc ứng viên **nhánh dense** | float \| null | -1–1 |
| `retrieval_mode` | **Mới**; `null` = `RAG_RETRIEVAL_MODE` | `"dense"` \| `"hybrid"` \| null | |
| `rerank` | **Mới**; `null` = `RAG_RERANKER_ENABLED` | bool \| null | |
| `min_rerank_score` | **Mới**; `null` = `RAG_RERANK_MIN_SCORE` | float \| null | 0–1 |

`extra="forbid"` được giữ. Vì vậy các field mới phải được khai báo, nếu không request có field này sẽ bị trả 422.

Không có cách nào để *tắt* ngưỡng qua request khi `RAG_RERANK_MIN_SCORE` đã được đặt. Gửi `null` nghĩa là dùng giá trị cấu hình. Muốn bỏ ngưỡng thì gửi `min_rerank_score: 0`: theo bước 3, ngưỡng `≤ 0` được coi là tắt, nên các cửa sổ không được rerank cũng không bị loại.

`Retriever.retrieve()` nhận thêm `mode` và `rerank` (đều `None` = theo cấu hình). `select_windows` nhận `min_rerank_score` đã được resolve trong `RagService`.

**Thay đổi hành vi cần ghi rõ trong release note:** do `expand_neighbors` mặc định đổi thành `null`, request cũ không gửi field này sẽ nhận cửa sổ ±1 thay vì chỉ hit. Muốn giữ hành vi cũ thì gửi `expand_neighbors: 0`.

## 4.2 `SourceItem` (1 item = 1 cửa sổ)

| Field | Giá trị |
|---|---|
| `rank` | Thứ tự trong `sources`, bắt đầu từ 1; ứng với `[S{rank}]` |
| `role` | Luôn là `"hit"`. Literal giữ nguyên `Literal["hit","neighbor"]` để client đã sinh code từ schema cũ không hỏng |
| `score` | `rerank_score` nếu có, ngược lại `fused_score`. Ở dense mode, `fused_score` chính là cosine |
| `chunk_id`, `short_id`, `section`, `heading_path`, `hierarchy_level`, `page_number` | Theo `lead`, tức hit có `fused_score` cao nhất trong cửa sổ |
| `document_id`, `start_offset`, `end_offset`, `n_tokens`, `text` | Của cả cửa sổ |
| `chunk_ids` | **Mới**, `list[str]`: mọi chunk trong cửa sổ, theo offset |
| `hit_chunk_ids` | **Mới**, `list[str]`: các chunk là hit, theo fused giảm dần |
| `dense_score`, `bm25_score`, `fused_score`, `rerank_score` | **Mới**, `float \| null` |

## 4.3 `QueryResponse`, `Timing`

- `QueryResponse.retrieval_mode`: **mới**, mode thực tế đã chạy.
- `QueryResponse.reranker_model`: **mới**, `str | null`. Có giá trị chỉ khi rerank **thực sự** đã chạy (`result.reranked`).
- `Timing.rerank_ms`: **mới**, `float | null`. `Timing.retrieve_ms` từ bước này **không còn** gồm thời gian rerank. `total_ms` vẫn là tổng thời gian xử lý.
- `answer_status` và `warnings` giữ nguyên ý nghĩa. Các mã warning được liệt kê trong [README của spec](README.md#mã-warning-trong-response).

## 4.4 `GET /healthz`

Thêm các field sau, giữ nguyên field cũ:

```json
{"status":"ok","index_loaded":true,"n_chunks":1779,"llm_configured":true,
 "retrieval_mode":"hybrid","reranker_enabled":true,"reranker_loaded":true,"reranker_model":"BAAI/bge-reranker-v2-m3"}
```

`reranker_loaded=false` trong khi `reranker_enabled=true` nghĩa là model nạp lỗi lúc startup. Đây là tín hiệu để giám sát.

## 4.5 Định dạng lỗi của upload

Hiện tại các lỗi 400/413 của `/v1/documents/upload` đi qua handler `HTTPException` mặc định của FastAPI và trả `{"detail": "..."}`. Định dạng này khác với chuẩn `{"error": {...}}` mà `docs/API.md` mô tả cho phần còn lại của API. Bước này thống nhất lại:

| HTTP | `error.code` | Điều kiện |
|---|---|---|
| 400 | `unsupported_file` | Không phải `.md`, tên rỗng hoặc bắt đầu bằng `.` |
| 400 | `empty_file` | Nội dung rỗng sau `strip()` |
| 413 | `file_too_large` | Vượt `RAG_MAX_UPLOAD_BYTES` |
| 500 | `internal_error` | Chunking hoặc rebuild lỗi; file cũ đã được khôi phục |

Cách làm: thêm `class ApiError(Exception)` với `status_code`, `code`, `message`, kèm một exception handler dùng chung định dạng. `upload_document` ném `ApiError` thay cho `HTTPException`. Frontend không cần sửa, vì `errorMessage()` trong `app.js` đã đọc `payload.error.message` trước `payload.detail`.

## 4.6 Tài liệu và artifact

- `docs/examples/query_request.json`: thêm một ví dụ dùng `retrieval_mode`, `rerank`.
- `docs/examples/query_response.json`: có ít nhất một source với đủ field mới, và `timing_ms.rerank_ms`.
- Sinh lại OpenAPI: `python -m src.api.export_openapi` (ghi `docs/openapi.json`). Commit file này để reviewer thấy thay đổi schema.
- Frontend: không bắt buộc. Nếu làm, hiển thị `score` và `rerank_score` trên thẻ nguồn, và thêm một ô chọn `retrieval_mode`.

## Test (`tests/test_api.py`, dùng `TestClient` với `app.state` được gán fake)

- Request cũ (chỉ có `query`) → 200. Response có đủ field cũ và mới.
- `retrieval_mode="dense"` → mọi `bm25_score` là `null`; `retrieval_mode` của response là `"dense"`.
- `rerank=false` → `reranker_model` null, `rerank_ms` null, mọi `rerank_score` null.
- `min_rerank_score` ghi đè cấu hình; `min_rerank_score=0` vô hiệu hóa ngưỡng cấu hình.
- `expand_neighbors` bỏ trống → dùng cấu hình; `expand_neighbors=0` → mỗi `chunk_ids` chỉ có các hit.
- Field lạ → 422 `invalid_request`.
- Upload: `.txt` → 400 `unsupported_file`; file rỗng → 400 `empty_file`; quá lớn → 413 `file_too_large`. Mọi lỗi có `request_id`.
- `/healthz` có đủ field mới, kể cả khi `reranker=None`.
- Sau upload, `Retriever` mới dùng lại **cùng object** reranker (kiểm tra bằng `is`), và BM25 chứa chunk của tài liệu mới.

## Tiêu chí chấp nhận

- [ ] Test xanh. `docs/openapi.json` đã được sinh lại.
- [ ] Gọi `curl` theo `docs/API.md` trên index thật cho response khớp mô tả.
- [ ] Chạy frontend thủ công: upload và query vẫn hoạt động.

## Tài liệu cần cập nhật

- `docs/API.md`: viết lại bảng request, mô tả response (cửa sổ, field điểm, `rerank_ms`, `retrieval_mode`, `reranker_model`), bảng warning, bảng lỗi upload theo `error.code`, ví dụ `/healthz`, các biến cấu hình ở mục "Vận hành".
- `docs/PIPELINE.md`: bảng tham số query ở mục 3.
- `README.md`: ví dụ query có `retrieval_mode`/`rerank`; ghi chú về thay đổi mặc định `expand_neighbors`.
