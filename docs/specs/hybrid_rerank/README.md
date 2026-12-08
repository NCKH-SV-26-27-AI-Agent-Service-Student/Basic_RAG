# Spec triển khai: Hybrid search, cửa sổ ngữ cảnh và Rerank

Thiết kế gốc: [HYBRID_RERANK.md](../../HYBRID_RERANK.md). Thư mục này chia thiết kế đó thành các bước triển khai. Mỗi bước merge được độc lập, sau mỗi bước hệ thống vẫn chạy và đo được.

## Thứ tự các bước

| Bước | Spec | Nội dung | Phụ thuộc | Ảnh hưởng tới API công khai |
|---|---|---|---|---|
| 0 | [00_NEN_TANG.md](00_NEN_TANG.md) | Sửa lỗi lặp chunk và lỗi đọc biến môi trường rỗng; hạ tầng test, eval, golden set, số liệu baseline | – | Không (chỉ sửa lỗi) |
| 1 | [01_HYBRID_SEARCH.md](01_HYBRID_SEARCH.md) | BM25 tiếng Việt, điểm dense bổ sung, weighted fusion | 0 | Không đổi schema; `score` đổi nghĩa khi ở chế độ hybrid |
| 2 | [02_CUA_SO_NGU_CANH.md](02_CUA_SO_NGU_CANH.md) | Lọc trùng nội dung, cửa sổ lân cận rời nhau, chọn context | 1 | Không đổi schema; 1 source = 1 cửa sổ, `role` luôn là `hit` |
| 3 | [03_RERANK.md](03_RERANK.md) | Cross-encoder `bge-reranker-v2-m3`, fallback, ngưỡng | 2 | Thêm mã warning |
| 4 | [04_TICH_HOP_API.md](04_TICH_HOP_API.md) | Field request/response mới, healthz, upload error, docs API | 3 | Chỉ thêm field (tương thích ngược) |
| 5 | [05_DANH_GIA_TUNING.md](05_DANH_GIA_TUNING.md) | So sánh cấu hình, chọn `HYBRID_ALPHA`, `RERANK_MIN_SCORE`, ngân sách latency | 4 | Có thể đổi giá trị mặc định |

## Nguyên tắc chung

1. **Định nghĩa hoàn thành** của mọi bước:
   - `python -m pytest` chạy xanh và không tải model nào (dùng `FakeEmbedder`, `FakeReranker`).
   - Đã chạy eval trên golden set và lưu kết quả vào `src/eval/results/<bước>_<cấu hình>.json`.
   - Đã cập nhật các tài liệu ghi trong mục "Tài liệu cần cập nhật" của bước đó. Tài liệu chỉ mô tả những gì đã có trong code.
2. **Schema API chỉ được thêm field.** Mọi thay đổi request/response gom vào bước 4. Bước 1–3 chỉ điều khiển bằng biến môi trường.
3. Mọi cấu hình mới có prefix `RAG_`, được thêm vào `Settings` và `.env.example` **ngay trong bước giới thiệu nó**.
4. Kết quả phải xác định (deterministic): mọi phép sắp xếp đều có quy tắc xử lý khi bằng điểm.
5. Không sửa `src/chunking/md_chunker` và không bắt buộc ingest lại. Index Chroma hiện tại (1779 chunk) vẫn dùng được.

## Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| chunk | Đơn vị do `md_chunker` tạo ra, có `prev_link`/`next_link` |
| ứng viên (candidate) | Chunk do nhánh dense hoặc BM25 trả về |
| `U` | Hợp các ứng viên của hai nhánh (≤ 60 với ngân sách mặc định) |
| hit | Ứng viên còn lại sau lọc trùng và trở thành tâm của một cửa sổ, hoặc được gộp vào cửa sổ của hit mạnh hơn |
| cửa sổ (window) | Một hoặc nhiều chunk liền kề trong cùng document, gồm hit và lân cận. Các cửa sổ không chồng lên nhau |
| `[Sn]` | Nhãn nguồn trong prompt. Từ bước 2, mỗi nhãn ứng với một cửa sổ |

## Bảng cấu hình sau khi hoàn tất

| Biến | Mặc định | Bước |
|---|---:|---|
| `RAG_RETRIEVAL_MODE` | `hybrid` | 1 |
| `RAG_DENSE_CANDIDATES` | 30 | 1 |
| `RAG_BM25_CANDIDATES` | 30 | 1 |
| `RAG_HYBRID_ALPHA` | 0.5 | 1 (tune ở bước 5) |
| `RAG_BM25_K1` / `RAG_BM25_B` | 1.5 / 0.75 | 1 |
| `RAG_EXPAND_NEIGHBORS` | 1 | 2 |
| `RAG_EXPAND_MAX_TOKENS` | 512 | 2 |
| `RAG_DEDUP_CONTENT` | `true` | 2 |
| `RAG_RERANKER_ENABLED` | `true` | 3 |
| `RAG_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | 3 |
| `RAG_RERANKER_DEVICE` | rỗng (tự chọn) | 3 |
| `RAG_RERANK_MAX_LENGTH` | 512 | 3 |
| `RAG_RERANK_BATCH_SIZE` | 16 | 3 |
| `RAG_RERANK_MAX_CANDIDATES` | 0 (tất cả) | 3 (tune ở bước 5) |
| `RAG_RERANK_MIN_SCORE` | rỗng (tắt) | 3 (tune ở bước 5) |

## Mã warning trong response

| Mã | Bước | Điều kiện |
|---|---|---|
| `llm_not_configured` | đã có | `generate=true` nhưng chưa cấu hình LLM |
| `reranker_unavailable` | 3 | Có yêu cầu rerank nhưng model không nạp được hoặc đã tắt bằng cấu hình |
| `rerank_failed` | 3 | Lỗi khi chấm điểm ở request này; dùng thứ tự `fused_score` |
| `below_rerank_threshold` | 3 | Có cửa sổ nhưng tất cả đều dưới ngưỡng rerank |

## Các điểm làm rõ so với HYBRID_RERANK.md

Thiết kế gốc để ngỏ hoặc mâu thuẫn ở các điểm dưới đây. Các spec chốt như sau:

1. **`expand_neighbors` 0–2 và cửa sổ ±1.** Thuật toán cửa sổ được tổng quát hóa cho N lân cận mỗi phía (0–2). Mặc định N = `RAG_EXPAND_NEIGHBORS` = 1. Xem bước 2.
2. **Nơi build BM25.** BM25 được build trong `Retriever.__init__`, tức lúc API khởi động và sau mỗi lần upload. CLI ingest chỉ ghi index dense, không build BM25.
3. **`embed_with_heading` cho BM25** được đọc từ `manifest.json` của index, không đọc từ `Settings`. Nhờ vậy văn bản BM25 luôn khớp với văn bản đã dùng để embedding.
4. **Text của cửa sổ.** Offset giữa hai chunk liền kề có thể không liền nhau, vì chunker có thể bỏ khoảng trắng giữa các span. Text được nối trực tiếp nếu `end_offset == start_offset` của chunk kế tiếp, nếu không thì nối bằng `"\n\n"`.
5. **Hit gộp vào cửa sổ có sẵn** không mở rộng thêm lân cận của chính nó.
6. **Số ứng viên mỗi nhánh** là `max(RAG_*_CANDIDATES, top_k)`.
7. **`RAG_RERANK_MAX_CANDIDATES` = N > 0.** Chỉ N cửa sổ đầu theo `fused_score` được rerank. Các cửa sổ còn lại đứng sau, giữ thứ tự `fused_score`, có `rerank_score = null`.
8. **Ngưỡng rerank** chỉ áp dụng khi rerank thực sự chạy và ngưỡng > 0. Giá trị ≤ 0 nghĩa là tắt. Khi ngưỡng bật, cửa sổ không có `rerank_score` bị loại.
9. **Timing.** `retrieve_ms` không tính thời gian rerank. `rerank_ms` được tách riêng từ bước 4. Ở bước 3, `retrieve_ms` tạm thời gồm cả rerank.
10. **Chạy song song.** `Reranker.score` giữ một `threading.Lock` để các request không chạy model cùng lúc trên CPU.
11. **Chọn context** là một hàm thuần (`select_windows`), dùng chung cho `RagService` và script eval. Nhờ vậy eval đo đúng hành vi của API.
