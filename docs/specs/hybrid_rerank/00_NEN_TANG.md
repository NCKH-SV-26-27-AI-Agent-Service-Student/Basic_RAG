# Bước 0. Nền tảng: sửa lỗi, test, eval, baseline

**Phụ thuộc:** không. **API công khai:** không đổi, chỉ sửa lỗi.

## Mục tiêu

Trước khi đổi retrieval cần có ba thứ: hành vi hiện tại đúng, test chạy được mà không cần model, và một golden set đủ lớn để so sánh các cấu hình. Bước này không thêm tính năng.

## 0.1 Sửa lỗi lặp chunk trong `Retriever`

**Hiện trạng** (`src/rag_app/retriever.py`): khi `expand_neighbors > 0`, chunk B có thể được thêm làm lân cận của hit A, rồi lại được thêm lần nữa khi chính B là hit. Đoạn thêm hit không kiểm tra `roles`. Kết quả là `sources` chứa một chunk hai lần. Comment "Preserve hit role…" mô tả một hành vi mà code chưa làm.

**Sửa:**

- Khi gặp một hit đã có trong kết quả với vai trò `neighbor`, nâng phần tử đó **tại chỗ** thành `role="hit"` và gán `score`. Không thêm phần tử mới.
- Khi gặp một hit đã có với vai trò `hit` (Chroma không trả trùng, nhưng vẫn phòng), bỏ qua.
- Bất biến: không có hai `RetrievedChunk` nào trùng `chunk_id`.

Ở bước 2 code này sẽ được thay bằng thuật toán cửa sổ, nhưng vẫn cần sửa để API hiện tại đúng và để baseline ở 0.5 đo trên hành vi đúng.

## 0.2 Hạ tầng test

Tạo các file sau:

| File | Nội dung |
|---|---|
| `pytest.ini` | `testpaths = tests`, `asyncio_mode = auto`, `pythonpath = .` |
| `tests/conftest.py` | Fixture `make_chunks`, `fake_embedder`, `memory_index` |
| `tests/fakes.py` | `FakeEmbedder`; `FakeReranker` sẽ thêm ở bước 3 |
| `tests/test_retriever_dense.py` | Test cho 0.1 và hành vi dense hiện tại |
| `tests/test_prompt.py` | `parse_citations`: loại chỉ số ngoài phạm vi, giữ thứ tự, bỏ trùng |

**`FakeEmbedder`:**

- Có `name = "fake"`, `dim = 64`.
- Vector là bag-of-words băm: mỗi token theo `\w+` (sau khi lower) cộng 1 vào ô `hash(token) % dim`, rồi chuẩn hóa L2. Hash phải ổn định giữa các lần chạy, ví dụ dùng `zlib.crc32`, không dùng `hash()` vì Python ngẫu nhiên hóa hash chuỗi.
- `embed_query` và `embed_passages` dùng cùng một công thức. Không có prefix.

**`make_chunks(document_id, texts, *, heading_paths=None, n_tokens=None)`** trả `list[Chunk]` với:

- `chunk_id = f"{document_id}-{i}"`, `short_id = f"chk_{i+1:04d}"`.
- Offset liền nhau: `start_offset` của chunk i bằng tổng độ dài các text trước nó.
- `prev_link`/`next_link` nối các chunk trong cùng document.
- `n_tokens` mặc định là `len(text.split())`. Test có thể truyền giá trị riêng để kiểm tra ngân sách token.

**`memory_index`:** `VectorIndex(chunks, embeddings=FakeEmbedder.embed_passages(...), manifest={"embed_with_heading": True, ...})` với `collection=None`. Đây là đường legacy, không cần ChromaDB.

Cuối bước này `python -m pytest` phải chạy được trong môi trường đã cài `requirements.txt`, không cần mạng và không tải model.

## 0.3 Script eval

**Dọn dẹp:** xóa `eval/run_eval.py` ở thư mục gốc. File này import `chunking.rag_app`, một module không tồn tại, và trỏ tới `eval/golden.jsonl` cũng không tồn tại. Chỉ giữ `src/eval/run_eval.py`.

**Sửa `src/eval/run_eval.py`:**

- Tạo embedder bằng `create_retrieval_embedder(settings)` để tôn trọng `RAG_EMBEDDING_PROVIDER`. Hiện script luôn dùng `SentenceTransformerEmbedder`.
- `--golden` mặc định là `src/eval/golden.jsonl`.
- Thêm `--out PATH` để ghi JSON kết quả. Nếu không truyền thì in ra stdout.
- Kết quả gồm:
  - `config`: mọi tham số retrieval đã dùng, tên embedding model, số chunk của index, commit git (`git rev-parse --short HEAD`, có thể null).
  - `metrics`: xem bảng dưới.
  - `per_question`: id, rank của nguồn đúng đầu tiên, latency, `top3` gồm `document_id` và `heading_path`.
  - `failed`: danh sách id có `section_hit@5 = 0`.

**Chỉ số** (k ∈ {1, 3, 5}; chỉ tính trên câu hỏi có `expected_document_id`):

| Chỉ số | Định nghĩa |
|---|---|
| `doc_hit@k` | Trong k kết quả đầu có kết quả mang `document_id == expected_document_id` |
| `section_hit@k` | Trong k kết quả đầu có kết quả mà một chunk của nó cùng document và có `heading_path` bắt đầu bằng `expected_heading_path` |
| `mrr@5` | Trung bình `1/rank` của section hit đầu tiên trong 5 kết quả đầu, 0 nếu không có |
| `latency_ms.p50`, `latency_ms.p95` | Thời gian gọi retrieval, tính trên mọi câu hỏi |

"Kết quả" ở bước 0–1 là một hit; neighbor không được xếp hạng. Từ bước 2, kết quả là một cửa sổ và "chunk của nó" là mọi chunk trong cửa sổ.

Script chỉ đọc index, không ghi gì vào `data/index`.

## 0.4 Golden set

`src/eval/golden.jsonl` hiện chỉ có 1 dòng placeholder (`"sample"`), không ứng với tài liệu nào trong `resource_docs/`. Cần thay bằng bộ câu hỏi thật.

**Schema mỗi dòng:**

```json
{"id":"stsv-001","question":"…","expected_document_id":"so_tay_sinh_vien","expected_heading_path":"…","tags":["keyword"]}
```

- `expected_document_id` bằng `null` nghĩa là câu hỏi **không có đáp án** trong corpus. Loại câu này dùng để hiệu chỉnh ngưỡng ở bước 5 và không tính vào hit/MRR.
- `expected_heading_path` là prefix của `heading_path`. Chuỗi rỗng nghĩa là chỉ kiểm tra document.

**Yêu cầu nội dung** (tối thiểu 40 câu):

| Nhóm | Số câu | Ghi chú |
|---|---:|---|
| `so_tay_sinh_vien` (tiếng Việt) | ≥ 30 | |
| `urban_water_systems` (tiếng Anh) | ≥ 10 | |
| Tag `keyword` | ≥ 8 | Chứa mã, số, tên riêng. Đây là nhóm BM25 nên thắng |
| Tag `paraphrase` | ≥ 8 | Diễn đạt khác văn bản gốc. Đây là nhóm dense nên thắng |
| Tag `no_diacritics` | ≥ 4 | Câu hỏi tiếng Việt không dấu |
| Không có đáp án (`expected_document_id: null`) | ≥ 6 | |

Mỗi câu phải được kiểm tra thủ công: đáp án thực sự nằm dưới `expected_heading_path`.

**Điều kiện về dữ liệu:** `resource_docs/so_tay_sinh_vien.md` hiện chưa được track trong git. Golden set phụ thuộc vào file này, nên file phải được commit cùng golden set. Nếu nội dung tài liệu thay đổi, phải rà lại golden set.

## 0.5 Số liệu baseline

Chạy eval với cấu hình hiện tại (dense, `top_k=5`, `expand_neighbors=0`) trên index được build từ `resource_docs/`, rồi lưu kết quả vào `src/eval/results/00_dense_baseline.json`. Ghi cấu hình máy (CPU, RAM) vào `src/eval/results/README.md`, vì latency ở bước 3 sẽ được so với máy này.

## 0.6 Biến môi trường để trống

Với cấu hình hiện tại của `Settings`, biến để trống được đọc thành chuỗi rỗng:

- `RAG_EMBEDDING_DEVICE=` (đang có trong `.env.example`) cho ra `embedding_device == ""` chứ không phải `None`, rồi được truyền nguyên vào `SentenceTransformer(device="")`.
- Field kiểu số có thể là `None`, chẳng hạn `RAG_RERANK_MIN_SCORE=` ở bước 3, sẽ làm `Settings()` báo `ValidationError`.

**Sửa:** thêm vào `Settings` một `field_validator(..., mode="before")` áp cho **mọi field có kiểu `X | None`**, đổi chuỗi rỗng (sau `strip()`) thành `None`. Không dùng `env_ignore_empty=True`: cờ đó áp cho mọi biến, làm `RAG_QUERY_PREFIX=` / `RAG_PASSAGE_PREFIX=` (prefix rỗng cho model không phải E5, theo hướng dẫn trong `docs/LLM_APIS.md`) quay về mặc định `"query: "` / `"passage: "`.

Test: `RAG_EMBEDDING_DEVICE=` cho `None`; `RAG_QUERY_PREFIX=` vẫn cho `""`; các field ở bước 1–3 tự áp dụng validator khi được thêm.

## Tiêu chí chấp nhận

- [ ] Có test chứng minh một hit đồng thời là lân cận của hit khác chỉ xuất hiện một lần, với `role="hit"`.
- [ ] `python -m pytest` xanh và không truy cập mạng.
- [ ] Không còn `eval/run_eval.py`. `python -m src.eval.run_eval --out …` chạy được với cả hai embedding provider.
- [ ] Golden set ≥ 40 câu, đáp ứng bảng phân nhóm. `resource_docs/so_tay_sinh_vien.md` đã được track.
- [ ] Có `src/eval/results/00_dense_baseline.json`.
- [ ] Biến rỗng của field `X | None` được đọc thành `None`; prefix rỗng vẫn giữ nguyên (0.6).

## Tài liệu cần cập nhật

- `README.md`: thêm mục "Kiểm thử và đánh giá" với lệnh `python -m pytest` và `python -m src.eval.run_eval --out src/eval/results/<tên>.json`.
- `docs/PIPELINE.md`, mục 3: ghi rằng neighbor trùng với hit không bị lặp.
