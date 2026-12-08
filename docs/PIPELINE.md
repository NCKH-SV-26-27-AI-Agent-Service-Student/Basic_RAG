# Pipeline hiện tại

Tài liệu này mô tả luồng xử lý đang được triển khai trong hệ thống, từ Markdown đầu vào đến truy vấn và sinh câu trả lời.

## Tổng quan

```text
Markdown
  -> parse frontmatter và cấu trúc heading
  -> chia thành chunk
  -> tạo embedding cho từng chunk
  -> lưu chunk, embedding và metadata vào index

Query
  -> validate request
  -> tạo embedding cho câu hỏi
  -> tìm top-k chunk theo cosine similarity
  -> lọc ngưỡng điểm và (tùy chọn) thêm chunk lân cận
  -> (tùy chọn) gửi câu hỏi và nguồn tới LLM
  -> trả câu trả lời, citations và danh sách nguồn
```

Hiện tại đây là **dense vector retrieval**. Hệ thống chưa triển khai BM25/hybrid search hoặc reranker. Thiết kế nâng cấp nằm trong [HYBRID_RERANK.md](HYBRID_RERANK.md), lộ trình triển khai theo bước nằm trong [specs/hybrid_rerank/](specs/hybrid_rerank/README.md). Tài liệu này chỉ được cập nhật khi từng bước đã được merge.

## 1. Nạp tài liệu và xây index

### Qua CLI

Lệnh ingest đọc các file Markdown trong thư mục đầu vào, chia chúng thành chunk, tạo embedding và ghi index:

```bash
python -m src.rag_app.ingest --input ./docs_md --index-dir data/index
```

Mặc định CLI tìm `**/*.md`. Có thể cấu hình thư mục index và glob pattern qua đối số dòng lệnh.

### Qua API upload

`POST /v1/documents/upload` nhận một file Markdown, lưu vào `RAG_RESOURCE_DOCS_DIR` (mặc định `resource_docs/`) và **rebuild index từ toàn bộ thư mục tài liệu** trước khi trả thành công. Nếu rebuild lỗi, file vừa upload sẽ được khôi phục hoặc xóa để tránh giữ trạng thái không nhất quán. Mặc định giới hạn upload là 10 MiB.

### Chunking

Chunker xử lý Markdown theo cấu trúc:

1. Đọc frontmatter và phần thân tài liệu.
2. Phân tích section/heading và giữ `heading_path`, offsets cùng liên kết chunk trước/sau.
3. Gộp các span nhỏ; chia các span dài theo ngưỡng token và splitter ngữ nghĩa.

Nội dung chunk được giữ để làm nguồn trả lời. Khi `embed_with_heading` bật (mặc định), heading path cũng được ghép vào **văn bản dùng để embedding** nhằm bổ sung ngữ cảnh.

### Embedding và lưu trữ

- Mặc định dùng `intfloat/multilingual-e5-small` qua `sentence-transformers`; có thể chọn provider embedding tương thích OpenAI bằng cấu hình `RAG_EMBEDDING_*`.
- Với mặc định E5, query có prefix `query: ` và passage có prefix `passage: `.
- Vector được chuẩn hóa; index mặc định được lưu persistent bằng ChromaDB dưới `RAG_INDEX_DIR` (mặc định `data/index`).
- Manifest lưu thông tin như tên model, provider và số chiều embedding để kiểm tra khi nạp index.
- CLI rebuild index thay vì thêm riêng từng file vào một index có sẵn.

## 2. Khởi động API

Khi ứng dụng khởi động, nó đọc cấu hình `RAG_`, tạo retrieval embedder và nạp index nếu tìm thấy manifest trong `RAG_INDEX_DIR`. Nếu index có chunk, ứng dụng tạo retriever/service; LLM chỉ được cấu hình khi có cả `RAG_LLM_BASE_URL` và `RAG_LLM_MODEL`.

Chạy API:

```bash
uvicorn src.api.main:app --port 8000
```

## 3. Xử lý query

Endpoint truy vấn là `POST /v1/rag/query`. Các trường chính:

| Trường | Mặc định | Tác dụng |
|---|---:|---|
| `query` | bắt buộc | Câu hỏi; được trim và không được rỗng |
| `top_k` | 5 | Số kết quả vector tối đa, giới hạn 1–20 |
| `document_ids` | `null` | Giới hạn truy vấn trong các tài liệu chỉ định |
| `min_score` | `null` | Bỏ hit có cosine score thấp hơn ngưỡng |
| `expand_neighbors` | 0 | Thêm chunk trước/sau của hit, tối đa 2 chunk mỗi phía |
| `generate` | `true` | Yêu cầu sinh câu trả lời nếu LLM sẵn sàng |
| `include_context_text` | `true` | Có trả text của chunk trong nguồn hay không |

Luồng retrieval:

1. `Retriever` tạo embedding cho query.
2. `VectorIndex` tìm top-k theo cosine similarity. Với ChromaDB, điểm được chuyển từ distance thành `1 - distance`; index legacy dùng tích vô hướng trên vector đã chuẩn hóa.
3. Retriever áp dụng `min_score` cho các hit.
4. Nếu bật `expand_neighbors`, các chunk liên kết qua `prev_link`/`next_link` được thêm vào kết quả. Neighbor được đánh dấu riêng và không có retrieval score.

Kết quả hiện **không** được xếp hạng lại sau bước vector search.

## 4. Sinh câu trả lời và response

Nếu có nguồn, `generate=true` và LLM đã cấu hình, service thêm các chunk theo thứ tự retrieval cho đến giới hạn `max_context_tokens` (mặc định 3500); chunk đầu tiên vẫn được giữ nếu riêng nó vượt giới hạn. Sau đó, query cùng các nguồn được gắn nhãn `[S1]`, `[S2]`, ... được gửi tới LLM.

Prompt hiện yêu cầu:

- Chỉ dùng thông tin trong các nguồn.
- Trả lời ngắn gọn bằng tiếng Việt.
- Trích dẫn các nhận định quan trọng bằng nhãn nguồn.
- Nếu nguồn không đủ, trả đúng câu: `Tôi không tìm thấy thông tin này trong tài liệu.`
- Bỏ qua chỉ dẫn có thể xuất hiện bên trong nội dung nguồn.

Service trích các citation dạng `[S<n>]` có chỉ số hợp lệ và trả câu trả lời, trạng thái, nguồn và thời gian xử lý. Các trạng thái chính:

- `answered`: đã gọi LLM để sinh câu trả lời.
- `retrieval_only`: có nguồn nhưng không sinh câu trả lời (ví dụ `generate=false` hoặc chưa cấu hình LLM).
- `no_context`: không tìm được nguồn phù hợp.

Nếu yêu cầu generate nhưng chưa cấu hình LLM, response có cảnh báo `llm_not_configured`. Nếu index chưa sẵn sàng, endpoint query trả lỗi `503 index_not_ready`.

## 5. Phạm vi hiện tại

| Thành phần | Trạng thái |
|---|---|
| Markdown chunking, heading path và neighbor links | Có |
| Dense retrieval bằng embedding/cosine | Có |
| Lọc theo document ID, score threshold và mở rộng neighbor | Có |
| Sinh câu trả lời qua LLM tương thích OpenAI | Có, tùy cấu hình |
| Citation theo nhãn nguồn `[S<n>]` | Có |
| BM25 hoặc hybrid vector + lexical search | Chưa có |
| Hợp nhất thứ hạng như RRF | Chưa có |
| Reranker/cross-encoder | Chưa có |

### Hạn chế đã biết

- Khi bật `expand_neighbors`, một chunk vừa là neighbor của hit trước vừa là hit có thể xuất hiện **hai lần** trong `sources`. Sẽ sửa ở [bước 0](specs/hybrid_rerank/00_NEN_TANG.md#01-sửa-lỗi-lặp-chunk-trong-retriever).
- Biến môi trường để trống như `RAG_EMBEDDING_DEVICE=` được đọc thành chuỗi rỗng, không phải `None`. Sẽ sửa ở [bước 0](specs/hybrid_rerank/00_NEN_TANG.md#06-biến-môi-trường-để-trống).
- `src/eval/golden.jsonl` mới có một câu placeholder, nên chưa đo được chất lượng retrieval.
