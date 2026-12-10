# Bàn giao & Cập nhật Nhiệm vụ — `Basic_RAG`

> **Cập nhật:** 10/12/2026  
> **Thành viên thực hiện & phối hợp (vui lòng `git pull origin main` ở cả `Basic_RAG` và `ai-service` để thực hiện ngay):**
> - **Chủ trì (SV3 — Basic_RAG & `/ask`):** `@HuyNguyen075` — Nguyễn Quang Huy (`nguyenquanghuy07052004@gmail.com`)
> - **Phối hợp Voice & chấm chéo (SV2):** Minh Nguyệt (`minhnguyetpham2005@gmail.com`)
> - **Phối hợp tích hợp Backend/Web (SV4):** Nguyễn Tuấn Dũng (`hehwoh@gmail.com`)
> - **Leader / Điều phối (SV1):** `@huongmh14` — Hoàng Hướng (`huonghoang789hp@gmail.com`)
>
> **Kế hoạch tích hợp đầy đủ:** `ai-service/docs/plans/02-demo-15-12-handoff.md` (Phần B).  
> **Vì sao chuyển lõi sang `ai-service/app/rag/`:** Backend Java (`platform-backend-web`) gọi trực tiếp `POST /ask` ở `ai-service` (cổng `:8000`, contract `AiAnswer 0.1.0-draft`), giúp gọn thành 1 dịch vụ Python cho `/ask` và không thêm bước nhảy HTTP.

---

## 0. Kéo code mới nhất trước khi làm

```powershell
# Trong Basic_RAG
git fetch --all --prune
git checkout main
git pull origin main

# Trong ai-service
cd ..\ai-service
git fetch --all --prune
git checkout main
git pull origin main
```

---

## 1. Hiện trạng (10/12/2026) & Những việc cần hoàn thành ngay

- **Đã có trên `Basic_RAG` `main`:** lõi `md_chunker`, `embedder.py` (prefix `query:`/`passage:`), ChromaDB + in-memory BM25 hybrid search (`74d67ef`), reranker, log thời gian inference (`6e8eaf0`).
- **Còn thiếu (P0 cho Demo 15/12):**
  1. Dữ liệu Sổ tay SV K66/K67 dạng Markdown sạch + `manifest.csv` (có sẵn frontmatter metadata phân loại).
  2. Bộ **Golden Set tiếng Việt 50 câu** (`src/eval/golden.jsonl` hiện mới có đúng 1 dòng mẫu tiếng Anh `"What information is in this document?"`).
  3. Chuyển lõi sang `ai-service/app/rag/`, viết lại prompt tiếng Việt, sửa bug `service.py` cho nhánh `REFUSAL`, và nối `POST /ask` đúng `AiAnswer 0.1.0-draft`.

---

## 2. Nhiệm vụ chi tiết

### Giai đoạn 1 — Bắt buộc cho Demo 15/12 (P0)

1. **Chuẩn hóa Sổ tay SV → Markdown + gắn sẵn Metadata phân loại (`D10`)**
   - Chuyển PDF Sổ tay K66/K67 sang `ai-service/data/so-tay/*.md` theo cấp `# Chương` → `## Điều` → `### Mục`, kiểm tra tay toàn bộ bảng Markdown (thang điểm A+, môn ngành CNTT).
   - Tạo `manifest.csv`: `documentId,documentVersion,title,cohort,sourceUri`.
   - **Gắn sẵn YAML frontmatter** cho từng file (dùng cho phân quyền ở Giai đoạn 2):
     ```yaml
     ---
     doc_id: SO_TAY_K67
     classification: public   # public | student_only | staff_only
     domain: hoc_vu           # hoc_vu | ctsv | tai_chinh
     ---
     ```
2. **Giữ / Sửa / Bỏ khi chuyển sang `ai-service/app/rag/` (`D10b`, `D11`)**

   | File (`Basic_RAG/src/rag_app/`) | Quyết định | Việc cần làm |
   | :--- | :--- | :--- |
   | `embedder.py` | **Giữ nguyên** | Đã có prefix `query:` / `passage:` cho e5. Preload trong FastAPI `lifespan`. |
   | `index_store.py`, `retriever.py` | **Giữ nguyên (GĐ1)** | Dùng được ngay cả dense lẫn hybrid BM25 + reranker. |
   | `llm.py` | **Giữ & chỉnh env** | Đổi sang `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`; đặt timeout `15s` (QĐ-9). |
   | `settings.py` | **Sửa** | Đường dẫn dữ liệu → `data/so-tay/`; `top_k=5`. |
   | `ingest.py` | **Giữ CLI, bỏ hot-upload** | Bỏ luồng `rmtree` lúc runtime (dễ lỗi khóa file trên Windows); ingest trước bằng CLI. |
   | `prompt.py` | **Viết lại tiếng Việt** | Chỉ dùng thông tin trong NGUỒN, ≤ 120 từ, trích `[S1]`, thiếu căn cứ trả đúng `KHONG_DU_CAN_CU`, coi nguồn là dữ liệu. |
   | `service.py` | **Sửa bug REFUSAL** | Thay dòng luôn gán `status="answered"` bằng ánh xạ chuẩn `ANSWER` / `REFUSAL` (`NO_EVIDENCE`, `OUT_OF_SCOPE`, `CITATION_VALIDATION_FAILED`). |
   | `src/chunking/` | **Giữ & chỉnh** | Cắt theo Điều/Mục, giữ nguyên bảng kèm đường dẫn tiêu đề (lặp header nếu bảng dài). |
   | `main.py`, `eval/run_eval.py`, `resource_docs/urban_water_systems.md` | **Bỏ khi sang `ai-service`** | Thay bằng `/ask` của `ai-service`, `scripts/run_rag_eval.py`, và Sổ tay SV. |

3. **Ánh xạ trường `Basic_RAG` → `AiAnswer` (`0.1.0-draft`)**

   | `Basic_RAG` (`QueryResponse`) | `AiAnswer` | Quy tắc |
   | :--- | :--- | :--- |
   | `request_id` | `requestId` | Trả lại đúng `requestId` Java gửi lên. |
   | `answer_status` + `answer` | `outcome`, `answer`, `refusalReason` | `REFUSAL` ⇒ `answer = null`; đủ 3 mã `NO_EVIDENCE` / `OUT_OF_SCOPE` / `CITATION_VALIDATION_FAILED`. |
   | `sources[]` lọc theo `cited_ranks` | `citations[]` (`1..20`) | Chỉ lấy nguồn được trích `[Sx]`. |
   | `document_id` / `manifest` | `documentId`, `documentVersion` | Khớp `manifest.csv`. |
   | `chunk_id` / `heading_path` / `text` | `chunkId` (≤180), `label` (≤300), `excerpt` (≤1500) | `page`: `null` hoặc `>= 1`. |
   | `manifest.sourceUri` + slug | `sourceUri` | **Bắt đầu bằng `/`** (VD: `/docs/so-tay-k67#dieu-10`). |
   | `timing_ms.total_ms` / `llm_model` | `metrics.latencyMs` (`int`), `metrics.modelId` | `executionMode: "CLOUD"`, `routingMode: "CLOUD_ONLY"`, `fallbackUsed: false`. |

   - Viết unit test `ai-service/tests/test_ask_mapping.py` xác minh đủ 4 nhánh kết quả và mọi bất biến trên.

4. **Xây Bộ Golden Set tiếng Việt 50 câu (CHỈ để đánh giá — KHÔNG đem train)**
   - Tạo `ai-service/eval/questions.csv` (`35–40` câu `in_scope` + `10–15` câu `out_of_scope`, kèm `expected_answer` và `source_section`) và đồng bộ file eval trong `Basic_RAG` nếu chạy thử độc lập.
   - Viết `ai-service/scripts/run_rag_eval.py` xuất `rag_eval_<ngày>.csv`, đo Top-5 Recall, độ chính xác câu trả lời, tỷ lệ từ chối đúng, độ trễ.
   - **Mục tiêu đạt (CP4 — 12/12):** **≥ 80% đúng & ≥ 90% từ chối đúng** + phối hợp chấm chéo log giọng nói cùng Nguyệt + viết Phần 5 báo cáo 08.

### Giai đoạn 2 — Phân quyền Metadata & Golden Test khóa kín (P1 — NCKH)

5. **Phân quyền truy cập theo Metadata (Pre-filtering + Fail-Closed — không dùng RDD/DataFrame)**
   - Tách `classification` và `domain` ra **top-level metadata** trong `index_store.py` (giá trị đơn `str`/`bool` để Chroma `where` lọc được).
   - Lọc quyền **đồng bộ ở cả 3 vị trí** trong `retriever.py`: `index.search` (ChromaDB), `bm25.search`, và `build_windows` (neighbor expansion).
   - Áp dụng **Fail-Closed** (thiếu nhãn `classification` ⇒ mặc định ẩn). Danh sách nhãn được phép chỉ nhận từ **Policy tập trung ở Backend/Gateway** (không lấy từ client/LLM; không đưa điểm/học phí cá nhân vào Vector DB).
6. **Mở rộng Golden Test khóa kín:**
   - Mở rộng lên **80–120 câu Test khóa kín** (tách biệt hoàn toàn khỏi tập tinh chỉnh, tuyệt đối không dùng để train/tune bám câu) + **20–30 ca kiểm thử phân quyền** (`BOX_VOICE` công cộng vs `WEB` đã đăng nhập) để chốt số liệu báo cáo NCKH.

---

## 3. Sau Demo

Repo `Basic_RAG` tiếp tục là sandbox thử nghiệm RAG (đối chiếu model embedding, hybrid alpha, reranker, metadata pre-filtering). Thay đổi nào đo có cải thiện trên Golden Set thì mở PR chuyển sang `ai-service`.
