# Bước 3. Rerank cửa sổ bằng cross-encoder

**Phụ thuộc:** bước 2. **Thiết kế:** [HYBRID_RERANK.md, phần 3](../../HYBRID_RERANK.md#phần-3-rerank-bằng-cross-encoder). **API công khai:** schema không đổi. Thêm các mã warning `reranker_unavailable`, `rerank_failed`, `below_rerank_threshold`. `score` là `rerank_score` khi đã rerank.

## Mục tiêu

Chấm lại các cửa sổ bằng `BAAI/bge-reranker-v2-m3` và sắp xếp theo điểm mới. Có thể áp ngưỡng tuyệt đối. Khi model không nạp được hoặc lỗi lúc chấm, hệ thống quay về thứ tự `fused_score` và trả warning, không trả lỗi HTTP.

## Phạm vi

| Có | Không |
|---|---|
| `src/rag_app/reranker.py` (mới): `Reranker`, `load_reranker` | Bật/tắt rerank và ghi đè ngưỡng theo từng request (bước 4) |
| Rerank trong `Retriever.retrieve()` | Field `rerank_score`, `reranker_model`, `rerank_ms` trong response (bước 4) |
| Ngưỡng trong `select_windows`, trạng thái `no_context` khi dưới ngưỡng | Chọn giá trị ngưỡng (bước 5) |
| Nạp model lúc startup, dùng lại sau upload | |
| Cấu hình `RAG_RERANKER_*`, `RAG_RERANK_*` | |

## 3.1 `Reranker`

```python
class Reranker:
    name: str
    def __init__(self, model_name: str, *, device: str | None, max_length: int, batch_size: int):
        import torch
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, max_length=max_length, device=device,
                                  activation_fn=torch.nn.Sigmoid())
        self._lock = threading.Lock()
    def score(self, query: str, passages: list[str]) -> list[float]   # cùng thứ tự với passages, trong [0, 1]
    def warmup(self) -> None                                          # score("warmup", ["warmup"])
```

- **Truyền `activation_fn=Sigmoid` tường minh.** Với model một nhãn, `CrossEncoder` mặc định đã dùng Sigmoid. Truyền tường minh để thang điểm [0, 1], tức thang của `RAG_RERANK_MIN_SCORE`, không phụ thuộc mặc định của phiên bản thư viện.
- `score()` gọi `model.predict([(query, p) …], batch_size=…, show_progress_bar=False)` **bên trong `self._lock`**, rồi chuyển sang `list[float]`. `passages` rỗng trả `[]` và không gọi model.
- Không bắt exception trong `score()`. Caller xử lý fallback ở 3.3.
- Sigmoid có thể bão hòa gần 1.0 nên nhiều cửa sổ có thể bằng điểm. Quy tắc phá hòa ở 3.3 xử lý trường hợp này.

```python
def load_reranker(settings) -> Reranker | None
```

- Trả `None` khi `settings.reranker_enabled` là false.
- Nếu không: tạo `Reranker`, gọi `warmup()`, log thời gian nạp và tên model ở mức INFO. Gặp **bất kỳ** exception nào (thiếu mạng, hết RAM, sai tên model) thì log ERROR kèm traceback và trả `None`. Ứng dụng vẫn khởi động.

## 3.2 Vòng đời trong API

- `lifespan`: gọi `app.state.reranker = await run_in_threadpool(load_reranker, s)` **trước** khi kiểm tra index. Lý do: lúc khởi động có thể chưa có index, và upload đầu tiên vẫn cần reranker.
- Mọi nơi tạo `Retriever` (lifespan, upload) truyền `reranker=app.state.reranker`. Upload **không** nạp lại model.
- Lần chạy đầu tiên tải khoảng 2.2 GB vào cache Hugging Face. Với Docker, mount `~/.cache/huggingface` thành volume để không tải lại mỗi lần khởi động container. Xem phần tài liệu bên dưới.

## 3.3 Rerank trong `Retriever.retrieve()`

```python
Retriever(index, embedder, settings, reranker: Reranker | None = None)
```

Sau khi đã có `windows` (bước 2), thực hiện theo thứ tự:

1. `want = settings.reranker_enabled`. Request ghi đè được giá trị này từ bước 4.
2. Nếu `not want` hoặc `windows` rỗng: không làm gì.
3. Nếu `want` nhưng `self.reranker is None`: thêm warning `reranker_unavailable`, giữ thứ tự fused.
4. Nếu không:
   - `head = windows[:N]` với `N = settings.rerank_max_candidates`, hoặc `head = windows` khi N = 0. `tail` là phần còn lại.
   - Gọi `self.reranker.score(query, [w.rerank_text for w in head])` và đo `rerank_ms`.
   - Lỗi: log WARNING, thêm warning `rerank_failed`. Mọi `rerank_score` giữ `None`, thứ tự fused giữ nguyên, `reranked=False`.
   - Thành công: gán `rerank_score`. `windows = sorted(head, key=(-rerank_score, -fused_score, thứ tự cũ)) + tail`. Đặt `reranked=True`, `reranker_model=self.reranker.name`.

`query` gửi vào reranker là query gốc, không có prefix `query: `.

## 3.4 Ngưỡng và chọn context

Mở rộng hàm ở bước 2:

```python
def select_windows(windows, *, top_k, max_context_tokens, min_rerank_score: float | None, reranked: bool)
    -> tuple[list[ContextWindow], bool]          # (selected, below_threshold)
```

- Ngưỡng có hiệu lực khi `min_rerank_score is not None`, `min_rerank_score > 0` **và** `reranked`. Giá trị `≤ 0` được coi là tắt ngưỡng. Khi đó chỉ giữ các cửa sổ có `rerank_score is not None and rerank_score >= min_rerank_score`. Cửa sổ thuộc `tail` (không được rerank) bị loại.
- Khi `reranked=False` (rerank tắt, không có model, hoặc lỗi), ngưỡng **không** được áp, vì `fused_score` không cùng thang với ngưỡng.
- `below_threshold = True` khi có cửa sổ trước ngưỡng nhưng không còn cửa sổ nào sau ngưỡng.
- Sau đó cắt `top_k` và áp ngân sách token như bước 2.

**`RagService`:**

- `min_rerank_score = settings.rerank_min_score`. Request ghi đè được giá trị này từ bước 4.
- Nếu `below_threshold`: `answer_status = "no_context"`, thêm warning `below_rerank_threshold`, **không gọi LLM**, `sources = []`. Quy tắc này áp dụng cho cả `generate=false`.
- `warnings` của response bằng `result.warnings` cộng với các warning của service.
- `SourceItem.score = w.rerank_score if w.rerank_score is not None else w.fused_score`.
- `timing_ms.retrieve_ms = result.retrieve_ms + (result.rerank_ms or 0)`. Bước 4 sẽ tách `rerank_ms` ra field riêng.

## 3.5 Cấu hình

| Biến | Kiểu | Mặc định | Ràng buộc |
|---|---|---:|---|
| `RAG_RERANKER_ENABLED` | bool | `true` | |
| `RAG_RERANKER_MODEL` | str | `BAAI/bge-reranker-v2-m3` | Tên bất kỳ mà `CrossEncoder` nạp được |
| `RAG_RERANKER_DEVICE` | str \| None | `None` | `cpu`, `cuda`, … |
| `RAG_RERANK_MAX_LENGTH` | int | 512 | 64–8192 |
| `RAG_RERANK_BATCH_SIZE` | int | 16 | 1–256 |
| `RAG_RERANK_MAX_CANDIDATES` | int | 0 | ≥ 0; 0 = tất cả |
| `RAG_RERANK_MIN_SCORE` | float \| None | `None` | 0–1 |

Trong `.env.example`, `RAG_RERANKER_DEVICE` và `RAG_RERANK_MIN_SCORE` để trống. Giá trị rỗng được đọc thành `None` nhờ validator ở bước 0, mục 0.6. Nếu thiếu validator, `RAG_RERANK_MIN_SCORE=` sẽ làm `Settings` báo lỗi validate.

`requirements.txt` không cần thêm gì, vì `CrossEncoder` có sẵn trong `sentence-transformers`.

## Test (`tests/test_rerank.py`; `FakeReranker` thêm vào `tests/fakes.py`)

`FakeReranker` có `name="fake-reranker"` và `score()` trả điểm theo một bảng `{text_contains: score}` cho trước. Có cờ `fail=True` để ném exception.

- Sắp xếp theo rerank; bằng điểm rerank thì theo fused.
- `RERANK_MAX_CANDIDATES = 2`: chỉ hai cửa sổ đầu có `rerank_score`; `tail` giữ thứ tự fused và đứng sau.
- `reranker=None` và `enabled=True` → warning `reranker_unavailable`, thứ tự fused.
- `enabled=False` → không có warning, `FakeReranker.score` không được gọi.
- `fail=True` → warning `rerank_failed`, thứ tự fused, `reranked=False`.
- Ngưỡng:
  - Lọc đúng.
  - Không còn cửa sổ nào → `no_context`, `below_rerank_threshold`, LLM giả **không** được gọi.
  - Ngưỡng bị bỏ qua khi `reranked=False` hoặc khi ngưỡng `= 0`.
  - Cửa sổ thuộc `tail` bị loại khi ngưỡng bật.
- `load_reranker` trả `None` và không ném exception khi constructor lỗi. Dùng monkeypatch, không tải model thật.
- `Reranker.score` gọi model qua lock. Dùng model giả và kiểm tra hai thread không chạy `predict` đồng thời.

Một test tích hợp với model thật, đánh dấu `@pytest.mark.slow` và mặc định bị bỏ qua: nạp model, chấm một cặp liên quan và một cặp không liên quan, kiểm tra điểm cặp liên quan lớn hơn.

## Tiêu chí chấp nhận

- [ ] Test xanh. `python -m pytest -m slow` chạy được trên máy có model.
- [ ] Startup thành công cả khi tên model sai: log lỗi, query trả warning `reranker_unavailable`.
- [ ] Đã lưu eval `03_hybrid_rerank.json` và `03_hybrid_rerank_max20.json` (`--rerank/--no-rerank`, `--rerank-max-candidates`). Mỗi file có **latency p50/p95 của riêng phần rerank** đo trên máy ghi ở bước 0.
- [ ] Nếu p95 của rerank trên máy CPU vượt 10 giây, PR phải đề xuất cấu hình thay thế (`RERANK_MAX_CANDIDATES`, `RERANK_MAX_LENGTH`, hoặc model nhỏ hơn như `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`). Quyết định cuối cùng được chốt ở bước 5.

## Tài liệu cần cập nhật

- `docs/PIPELINE.md`: thêm bước rerank vào sơ đồ và mục 3; bảng phạm vi (Reranker/cross-encoder → **Có**); bỏ câu "Kết quả hiện không được xếp hạng lại"; mục 4 thêm trạng thái `no_context` do ngưỡng.
- `docs/API.md`: `score` là rerank score (0–1) khi đã rerank; bảng mã warning.
- `docs/RAG_METHODS.md`: mục "Reranking" mới; dependency `sentence-transformers` dùng cho cả `CrossEncoder`.
- `README.md`: cảnh báo về dung lượng tải model và RAM; cách tắt bằng `RAG_RERANKER_ENABLED=false`; volume cache Hugging Face trong lệnh `docker run`.
- `.env.example`: các biến mới.
