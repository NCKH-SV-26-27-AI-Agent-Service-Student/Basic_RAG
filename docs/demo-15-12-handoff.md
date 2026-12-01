# Bàn giao Demo 15/12/2026 — `Basic_RAG`

> **Phụ trách:** Huy (SV3) · **Trạng thái:** đã duyệt 01/12/2026
> **Kế hoạch chính của Huy nằm ở:** `ai-service/docs/plans/02-demo-15-12-handoff.md` — Phần B. File này chỉ hướng dẫn **chuyển lõi** từ repo này sang `ai-service/app/rag/`.
> **Vì sao chuyển:** Backend Java gọi `POST /ask` ở `ai-service` (contract `0.1.0-draft`, đã có xác thực Bearer ở nhánh task-01). Giữ RAG trong `ai-service` ⇒ chỉ 1 dịch vụ Python cho `/ask`, không thêm 1 bước gọi HTTP.

---

## 1. Trước khi chuyển (03/12, ~30 phút)

```powershell
cd Basic_RAG
git status          # có file sửa chưa commit thì commit/stash trước
git pull            # local đang sau origin/main 1 commit
```
Chạy thử 1 lần bản gốc (`uvicorn` + `POST /v1/rag/query`) với file mẫu để chắc môi trường cài đủ.

## 2. Giữ / Sửa / Bỏ từng file

| File (`src/rag_app/`) | Quyết định | Ghi chú |
| :--- | :--- | :--- |
| `embedder.py` | **Giữ nguyên** | Đã có prefix `query:` / `passage:` cho e5 (dòng 21–22). |
| `index_store.py`, `retriever.py` | **Giữ nguyên** | |
| `llm.py` | **Giữ** | Đổi biến môi trường sang `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (07 mục 3.2); thêm timeout 15 s. |
| `settings.py` | **Sửa** | Đường dẫn dữ liệu → `data/so-tay/`; `top_k=5`. |
| `ingest.py` | **Giữ, bỏ phần hot-upload** | `rmtree` ở dòng 67 dễ lỗi trên Windows — demo chỉ ingest 1 lần bằng lệnh, không upload lúc chạy. |
| `prompt.py` | **Viết lại tiếng Việt** | Câu từ chối cố định `KHONG_DU_CAN_CU` — xem Phần B3. |
| `service.py` | **Sửa** | Dòng 18 luôn gán `status="answered"` kể cả khi LLM từ chối ⇒ thay bằng bảng ánh xạ `outcome`/`refusalReason` ở Phần B3. |
| `main.py` (`/v1/rag/query`, `/v1/documents/upload`) | **Bỏ** | Thay bằng `/ask` có sẵn trong `ai-service/app/main.py`. |
| `src/chunking/` | **Giữ phần Markdown chunker** | Chỉnh theo QĐ-7: cắt theo Điều/Mục, giữ nguyên bảng. |
| `eval/run_eval.py` | **Bỏ** | Đang lỗi import; thay bằng `ai-service/scripts/run_rag_eval.py`. |
| `resource_docs/urban_water_systems.md` | **Bỏ** | Thay bằng Sổ tay SV. |

## 3. Ánh xạ trường Basic_RAG → `AiAnswer` (0.1.0-draft)

| Basic_RAG (`QueryResponse`) | `AiAnswer` | Cách đổi |
| :--- | :--- | :--- |
| `request_id` | `requestId` | Dùng **requestId do Java gửi**, không tự sinh. |
| `answer_status` + `answer` | `outcome`, `answer`, `refusalReason` | Bảng ở Phần B3. REFUSAL ⇒ `answer=null`. |
| `sources[]` lọc theo `cited_ranks` | `citations[]` (1..20) | Chỉ lấy nguồn được trích `[Sx]`. |
| `source.document_id` | `documentId` | Khớp `manifest.csv`. |
| — | `documentVersion` | Từ `manifest.csv`. |
| `source.chunk_id` | `chunkId` | Cắt ≤ 180 ký tự. |
| `source.heading_path` | `label` | Ví dụ "Sổ tay K67 – Điều 10. Thang điểm" (≤ 300). |
| `source.page_number` | `page` | `null` hoặc ≥ 1. |
| `source.text` | `excerpt` | Cắt ≤ 1500 ký tự. |
| — | `sourceUri` | `manifest.sourceUri + "#" + slug(Điều)` — **bắt đầu bằng `/`**. |
| `timing_ms.total_ms` (float) | `metrics.latencyMs` | `int(round(...))`. |
| `llm_model` | `metrics.modelId` | |
| — | `executionMode`, `routingMode`, `fallbackUsed` | `"CLOUD"`, `"CLOUD_ONLY"`, `false`. |
| — | `confidence` | `null` (không bịa số). |

## 4. Sau demo

Repo này giữ làm nơi thử nghiệm RAG (so sánh model embedding, BM25…). Thay đổi nào tốt thì chuyển sang `ai-service` bằng PR.
