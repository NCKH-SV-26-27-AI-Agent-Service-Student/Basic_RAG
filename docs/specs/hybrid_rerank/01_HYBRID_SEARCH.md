# Bước 1. Hybrid search (dense + BM25)

**Phụ thuộc:** bước 0. **Thiết kế:** [HYBRID_RERANK.md, phần 1](../../HYBRID_RERANK.md#phần-1-hybrid-search-dense--bm25). **API công khai:** schema không đổi. Ở chế độ hybrid, `sources[].score` là `fused_score` thay vì cosine.

## Mục tiêu

Lấy ứng viên từ hai nhánh dense và BM25, bổ sung điểm còn thiếu, gộp điểm bằng weighted fusion rồi xếp hạng. Đầu ra của `Retriever` vẫn là `list[RetrievedChunk]` để `RagService` và API chạy như cũ. Việc mở rộng lân cận vẫn dùng logic cũ (đã sửa ở bước 0) cho tới bước 2.

## Phạm vi

| Có | Không |
|---|---|
| `src/rag_app/lexical.py` (mới): `vi_tokenize`, `BM25Index` | Cửa sổ, lọc trùng nội dung (bước 2) |
| `VectorIndex.dense_scores()` | Rerank (bước 3) |
| Fusion và các field điểm trong `RetrievedChunk` | Field mới trong request/response (bước 4) |
| Cấu hình `RAG_RETRIEVAL_MODE`, `RAG_DENSE_CANDIDATES`, `RAG_BM25_CANDIDATES`, `RAG_HYBRID_ALPHA`, `RAG_BM25_K1`, `RAG_BM25_B` | |
| Dependency `bm25s` (kéo theo `scipy`) | |

## 1.1 `vi_tokenize(text) -> list[str]`

Giữ nguyên như thiết kế: chuẩn hóa NFC, `lower()`, tách âm tiết bằng `re.findall(r"\w+")`, nối thêm bigram `a_b` cho mỗi cặp âm tiết liền kề. Trả về âm tiết trước, bigram sau.

- Không bỏ dấu và không dùng stopword.
- Chuỗi rỗng hoặc chỉ có ký tự đặc biệt trả về `[]`.
- Hàm thuần, không có trạng thái, được dùng chung cho corpus và query.

## 1.2 `BM25Index`

```python
class BM25Index:
    def __init__(self, chunks: list[Chunk], *, embed_with_heading: bool, k1: float, b: float): ...
    def scores(self, query: str, *, document_ids: set[str] | None = None) -> np.ndarray  # shape (n_chunks,)
    def search(self, query: str, top_k: int, *, document_ids: set[str] | None = None) -> list[tuple[int, float]]
```

- **Văn bản index** cho chunk i là `heading_path + "\n\n" + text` nếu `embed_with_heading` và `heading_path` khác rỗng, ngược lại chỉ `text`. Công thức này giống `VectorIndex.build`.
- **Chỉ số:** `corpus_tokens[i]` ứng với `chunks[i]`, cùng chỉ số với `VectorIndex.chunks`.
- **Build:** `bm25s.BM25(k1=k1, b=b)`, rồi `.index(corpus_tokens, show_progress=False)`. `bm25s` nhận trực tiếp danh sách các list token dạng chuỗi.
- **Token lạ:** trước khi chấm, loại các token của query không có trong `self.bm25.vocab_dict`. Nếu không còn token nào, `scores()` trả mảng 0 và `search()` trả `[]`. Không được gọi `get_scores` với token lạ hoặc list rỗng.
- **Lọc document:** `get_scores(tokens, weight_mask=mask)` với `mask[i] = 1.0` nếu `chunks[i].document_id ∈ document_ids`, ngược lại 0. Khi `document_ids is None` thì không truyền mask.
- **`search()`:** chỉ trả chunk có điểm > 0, sắp theo (điểm giảm dần, chỉ số tăng dần), lấy `top_k` phần tử đầu.
- **Corpus rỗng** (0 chunk): không gọi `bm25s`; `scores()` trả mảng rỗng, `search()` trả `[]`.
- Ghi log thời gian build ở mức INFO.

## 1.3 `VectorIndex.dense_scores(qvec, indices) -> dict[int, float]`

Trả cosine cho các chỉ số chunk được hỏi.

- **Chroma:** gọi `collection.get(ids=[chunks[i].chunk_id …], include=["embeddings"])`. Chroma **không bảo đảm thứ tự** id trả về, nên phải ánh xạ lại theo `ids`. Điểm bằng tích vô hướng với `qvec`, vì vector lưu đã được embedder chuẩn hóa, nên cùng thang với `1 - distance` của `search()`.
- **Legacy:** `self.embeddings[indices] @ qvec`.
- `indices` rỗng trả `{}`.

Chỉ số không có trong index là lỗi lập trình. Hàm báo lỗi rõ ràng (`KeyError`), không lặng lẽ bỏ qua.

## 1.4 Thay đổi `Retriever`

```python
class Retriever:
    def __init__(self, index: VectorIndex, embedder: Embedder, settings: Settings): ...
        # self.bm25 = BM25Index(index.chunks, embed_with_heading=index.manifest.get("embed_with_heading", True),
        #                       k1=settings.bm25_k1, b=settings.bm25_b)
    def candidates(self, query, *, top_k, document_ids, min_score, mode) -> list[Candidate]
    def retrieve(self, query, *, top_k=5, document_ids=None, min_score=None, expand_neighbors=0) -> list[RetrievedChunk]
```

- Constructor nhận thêm `settings`. Hai nơi tạo `Retriever` (lifespan và upload trong `http_api.py`) và `src/eval/run_eval.py` phải truyền `settings`.
- `embed_with_heading` được đọc từ **manifest của index**, không đọc từ `Settings`.
- `mode` lấy từ `settings.retrieval_mode`. Request chưa ghi đè được mode cho tới bước 4.

**`candidates()`** trả các ứng viên đã sắp theo `fused_score`:

```python
@dataclass
class Candidate:
    index: int                 # chỉ số trong VectorIndex.chunks
    dense_score: float | None
    bm25_score: float | None   # None ở dense mode
    fused_score: float
```

**Dense mode:**

1. Lấy `n_dense = max(dense_candidates, top_k)` kết quả dense.
2. Lọc `min_score`.
3. `fused_score = dense_score`, `bm25_score = None`.
4. Thứ tự giống `VectorIndex.search` hiện tại.

**Hybrid mode:**

1. Dense lấy `n_dense = max(dense_candidates, top_k)` kết quả, rồi lọc `min_score`. **`min_score` chỉ lọc nhánh dense.**
2. BM25 lấy `max(bm25_candidates, top_k)` kết quả qua `search()`.
3. `U` = hợp chỉ số của hai nhánh. Nếu `U` rỗng thì trả `[]`.
4. **Bổ sung điểm:** điểm BM25 lấy từ `scores()`, tính một lần cho cả corpus. Điểm dense còn thiếu tính bằng `dense_scores()`. Chunk vào `U` qua BM25 vẫn được giữ, kể cả khi cosine của nó thấp hơn `min_score`.
5. **Min-max trên `U`**, riêng từng nhánh: `norm(x) = (x - min) / (max - min)`. Nếu `max - min < 1e-9` thì mọi giá trị là `1.0` khi `max > 0`, ngược lại `0.0`.
6. `fused = alpha * norm_dense + (1 - alpha) * norm_bm25`.
7. Sắp theo `fused` giảm dần, bằng điểm thì chỉ số tăng dần.

Chỉ áp `document_ids` cho cả hai nhánh. Nếu `document_ids` chỉ chứa document không tồn tại thì kết quả rỗng.

**`retrieve()` (trạng thái trung gian của bước 1):**

- Lấy `candidates()[:top_k]` làm hit.
- Mở rộng lân cận như bước 0.
- `RetrievedChunk` thêm `dense_score`, `bm25_score`, `fused_score`. Với neighbor, cả ba là `None`.
- `RetrievedChunk.score = fused_score`, nên ở dense mode giá trị này vẫn là cosine như trước.

`RagService` không phải đổi. `SourceItem.score` nhận `RetrievedChunk.score`.

## 1.5 Cấu hình

Thêm vào `Settings` và `.env.example`, trong mục "Retrieval and context":

| Biến | Kiểu | Mặc định | Ràng buộc |
|---|---|---:|---|
| `RAG_RETRIEVAL_MODE` | `Literal["dense","hybrid"]` | `hybrid` | |
| `RAG_DENSE_CANDIDATES` | int | 30 | 1–200 |
| `RAG_BM25_CANDIDATES` | int | 30 | 1–200 |
| `RAG_HYBRID_ALPHA` | float | 0.5 | 0–1 |
| `RAG_BM25_K1` | float | 1.5 | > 0 |
| `RAG_BM25_B` | float | 0.75 | 0–1 |

Ràng buộc được kiểm tra bằng `Field(ge=…, le=…)` của pydantic. Cấu hình sai làm ứng dụng lỗi khi khởi động.

`requirements.txt`: thêm `bm25s`. Khi triển khai, ghi phiên bản đã kiểm thử trong PR.

## Test (`tests/test_lexical.py`, `tests/test_hybrid.py`)

- `vi_tokenize`: chuỗi NFD và NFC cho cùng kết quả; giữ dấu (`"mà"` khác `"ma"`); bigram đúng thứ tự; số và mã (`"ISO 9001"` → `iso`, `9001`, `iso_9001`); chuỗi chỉ có ký tự đặc biệt → `[]`.
- `BM25Index`: chỉ số khớp với `chunks`; query toàn token lạ → `[]` và không có exception; `document_ids` loại đúng chunk; `search` không trả điểm 0; heading được đưa vào text khi `embed_with_heading=True`.
- `dense_scores`: legacy trả đúng tích vô hướng. Chroma được test trong một test đánh dấu `@pytest.mark.chroma`, dùng `PersistentClient` trên `tmp_path`, và kiểm tra thứ tự id bị đảo.
- Fusion:
  - Chunk chỉ do BM25 tìm ra vẫn có `dense_score` thật, không phải 0.
  - Trường hợp `max == min` theo quy tắc 1.0/0.0.
  - `alpha = 1` cho thứ tự giống dense trên `U`; `alpha = 0` cho thứ tự giống BM25.
  - Bằng điểm thì chỉ số nhỏ đứng trước.
  - `min_score` không loại hit đến từ BM25.
- Dense mode cho kết quả giống hệt bước 0, dùng làm test hồi quy.

## Tiêu chí chấp nhận

- [ ] Test xanh. Với `RAG_RETRIEVAL_MODE=dense`, mọi test của bước 0 vẫn xanh.
- [ ] API khởi động được với index Chroma hiện có, thời gian build BM25 được log. Với 1779 chunk, mức mong đợi dưới 1 giây.
- [ ] Đã lưu eval: `01_dense.json`, `01_hybrid_a0.3.json`, `01_hybrid_a0.5.json`, `01_hybrid_a0.7.json`. Script eval có thêm `--mode` và `--alpha`, ghi đè cấu hình qua `Settings(retrieval_mode=…, hybrid_alpha=…)`.
- [ ] `section_hit@5` của hybrid (α = 0.5) trên nhóm `keyword` không thấp hơn dense. Nếu thấp hơn, ghi lý do trong PR trước khi merge.

## Tài liệu cần cập nhật

- `docs/PIPELINE.md`: sơ đồ tổng quan (nhánh BM25 và fusion); mục 3 "Luồng retrieval"; bảng "Phạm vi hiện tại" (BM25/hybrid → **Có**; weighted score fusion → **Có**; RRF vẫn **Không**, vì đã bị loại có chủ đích); bỏ câu "Hệ thống chưa triển khai BM25/hybrid search".
- `docs/RAG_METHODS.md`: mục "Retrieval và context" (hybrid, tokenizer tiếng Việt); "Dependencies chính" (`bm25s`).
- `docs/API.md`: `min_score` chỉ lọc nhánh dense; `score` trong `sources` là `fused_score` (0–1) ở hybrid mode và cosine ở dense mode.
- `README.md`, `.env.example`: các biến mới.
