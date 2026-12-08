# Bước 5. Đánh giá và tuning

**Phụ thuộc:** bước 4. **Thiết kế:** [HYBRID_RERANK.md, mục 4.6](../../HYBRID_RERANK.md#46-kiểm-thử-và-đánh-giá). **API công khai:** không đổi schema. Có thể đổi **giá trị mặc định** của cấu hình.

## Mục tiêu

Dùng golden set (bước 0) để so sánh các cấu hình, rồi chốt bằng số liệu giá trị cho `RAG_HYBRID_ALPHA`, `RAG_RERANK_MIN_SCORE`, `RAG_RERANK_MAX_CANDIDATES` và `RAG_EXPAND_NEIGHBORS`. Kết quả được ghi thành một báo cáo trong repo.

## 5.1 Script eval

Mọi tùy chọn đã có từ các bước trước. Bước này thêm:

- `--answerable-only` / `--unanswerable-only`: lọc câu hỏi theo `expected_document_id`.
- Với mỗi câu hỏi, chạy `select_windows` với ngưỡng đang thử (cùng hàm `RagService` dùng). Từ đó tính:
  - `rejected`: câu bị trả `no_context`.
  - `false_reject_rate`: tỉ lệ câu **có** đáp án bị `rejected`.
  - `true_reject_rate`: tỉ lệ câu **không có** đáp án bị `rejected`.
- `--sweep-min-rerank-score 0,0.05,0.1,…,0.9`: chạy rerank **một lần**, rồi áp các ngưỡng trên điểm đã lưu, không chấm lại.
- Latency tách riêng `retrieve_ms` và `rerank_ms` (p50, p95).

Eval vẫn không gọi LLM. Chất lượng câu trả lời nằm ngoài phạm vi spec này.

## 5.2 Ma trận cấu hình

Chạy trên cùng index và cùng máy với bước 0. Lưu kết quả vào `src/eval/results/05_<tên>.json`.

| Tên | mode | alpha | expand | rerank | max_candidates |
|---|---|---:|---:|---|---:|
| `dense` | dense | – | 1 | tắt | – |
| `hybrid_a{0.3,0.5,0.7}` | hybrid | 0.3 / 0.5 / 0.7 | 1 | tắt | – |
| `dense_rerank` | dense | – | 1 | bật | 0 |
| `hybrid_rerank` | hybrid | (alpha tốt nhất) | 1 | bật | 0 |
| `hybrid_rerank_max{10,20}` | hybrid | (alpha tốt nhất) | 1 | bật | 10 / 20 |
| `hybrid_rerank_n{0,2}` | hybrid | (alpha tốt nhất) | 0 / 2 | bật | (lựa chọn tốt nhất) |

## 5.3 Quy tắc chọn

Thực hiện theo thứ tự. Mỗi quyết định phải ghi lại số liệu đã dựa vào.

1. **`RAG_HYBRID_ALPHA`:** chọn giá trị có `mrr@5` cao nhất giữa các cấu hình `hybrid_a*` **không rerank**. Alpha chỉ ảnh hưởng khi reranker tắt hoặc lỗi, hoặc khi cửa sổ tranh lân cận (HYBRID_RERANK.md, mục 1.5). Vì vậy alpha được tối ưu cho đường fallback. Nếu chênh lệch giữa các giá trị < 0.02 thì giữ 0.5.
2. **`RAG_RETRIEVAL_MODE`:** giữ `hybrid` nếu `hybrid_rerank` không kém `dense_rerank` quá 0.02 ở `section_hit@5`, ngược lại chuyển sang `dense` và ghi lý do.
3. **`RAG_RERANK_MAX_CANDIDATES`:** ngân sách là **p95 của `rerank_ms` ≤ 8000 ms** trên máy CPU đã ghi ở bước 0. Chọn N nhỏ nhất (0 = tất cả, được ưu tiên nếu đạt ngân sách) mà `section_hit@5` giảm không quá 0.02 so với N = 0. Nếu không N nào đạt ngân sách, thử `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` và báo cáo cả hai lựa chọn để quyết định.
4. **`RAG_EXPAND_NEIGHBORS`:** giữ 1 trừ khi 0 hoặc 2 tăng `section_hit@5` ít nhất 0.03.
5. **`RAG_RERANK_MIN_SCORE`:** trên kết quả sweep, chọn ngưỡng **lớn nhất** có `false_reject_rate ≤ 0.05`. Nếu ngưỡng đó cho `true_reject_rate < 0.5`, nghĩa là ngưỡng không phân biệt được câu có và không có đáp án, thì để `null` (tắt) và ghi lại đường cong.

Các ngưỡng 0.02, 0.03, 0.05, 0.5 và 8000 ms ở trên là mặc định của spec, chỉnh được trong PR nếu có lý do. Golden set ~40 câu nên mỗi câu tương đương khoảng 0.025. Vì vậy chênh lệch nhỏ hơn mức này coi là nhiễu.

## 5.4 Báo cáo

Tạo `docs/EVAL_HYBRID_RERANK.md` gồm:

- Ngày chạy, commit, cấu hình máy, số chunk của index, kích thước golden set theo nhóm.
- Bảng chỉ số cho từng cấu hình ở 5.2: `doc_hit@{1,3,5}`, `section_hit@{1,3,5}`, `mrr@5`, latency p50/p95. Tách riêng nhóm `keyword`, `paraphrase`, `no_diacritics`.
- Đường cong `false_reject_rate` / `true_reject_rate` theo ngưỡng.
- Các quyết định ở 5.3, kèm số liệu.
- Các câu vẫn thất bại ở cấu hình cuối, kèm nhận xét ngắn về nguyên nhân (chunking, tokenizer, thiếu dấu, …) làm đầu vào cho vòng sau.

## Tiêu chí chấp nhận

- [ ] Có đủ các file kết quả ở 5.2 và báo cáo `docs/EVAL_HYBRID_RERANK.md`.
- [ ] `Settings`, `.env.example` và bảng cấu hình trong [README của spec](README.md#bảng-cấu-hình-sau-khi-hoàn-tất) dùng cùng giá trị mặc định đã chốt.
- [ ] Cấu hình cuối có `section_hit@5` không thấp hơn baseline `00_dense_baseline.json`. Nếu thấp hơn thì không được đổi mặc định.

## Tài liệu cần cập nhật

- `docs/HYBRID_RERANK.md`: đổi trạng thái thành "Đã triển khai". Ghi giá trị đã chốt cho `HYBRID_ALPHA` và `RERANK_MIN_SCORE`, kèm link tới báo cáo.
- `docs/PIPELINE.md`, `docs/API.md`, `README.md`, `.env.example`: các giá trị mặc định mới.
