# Thiết kế: Hybrid search, mở rộng ngữ cảnh và Rerank

Tài liệu này mô tả thiết kế cho phần nâng cấp retrieval. Nó được viết trước khi code. Mỗi phần ghi lại các lựa chọn đã cân nhắc và quyết định đã chốt.

> **Trạng thái: thiết kế, chưa triển khai.** Hệ thống đang chạy được mô tả trong [PIPELINE.md](PIPELINE.md). Thiết kế này được chia thành 6 bước triển khai, mỗi bước có spec riêng, trong [specs/hybrid_rerank/](specs/hybrid_rerank/README.md). Khi spec làm rõ hoặc khác với tài liệu này (xem mục "Các điểm làm rõ" trong README của spec), **spec được ưu tiên**.

## Tổng quan luồng mới

```text
Query
  -> [1] Hybrid search
        dense (Chroma, cosine)  top-30
        BM25  (bm25s)           top-30
        -> union (≤ 60 chunk) -> weighted score fusion
  -> [2] Lọc trùng nội dung -> cửa sổ ±1 lân cận (≤ 512 token), các cửa sổ rời nhau
  -> [3] Rerank cửa sổ bằng bge-reranker-v2-m3
        -> (tùy chọn) ngưỡng rerank -> top_k cửa sổ trong max_context_tokens
  -> LLM (mỗi [Sn] = một cửa sổ)
```

---

## Phần 1. Hybrid search (dense + BM25)

### 1.1 Quyết định

| Hạng mục | Lựa chọn | Phương án đã loại | Lý do |
|---|---|---|---|
| Engine BM25 | `bm25s`, build lại lúc startup và sau mỗi lần ingest/upload | `rank_bm25`, SQLite FTS5, tự viết | Nhanh (sparse matrix). Build từ chính danh sách chunk đã load từ Chroma nên không thể lệch với index dense. Corpus nhỏ nên build mất dưới 1 giây, không cần lưu file. |
| Tách từ tiếng Việt | Âm tiết + bigram âm tiết | pyvi/underthesea, chỉ âm tiết | Xấp xỉ từ ghép (`học_phí`) mà không cần model tách từ và không thêm dependency nặng. |
| Fusion | Weighted score: min-max normalize từng nhánh, `alpha·dense + (1−alpha)·bm25` | RRF, union không xếp hạng | Điều chỉnh được trọng số giữa hai nhánh. Cần golden set để tune `alpha`. |
| Ngân sách ứng viên | 30 mỗi nhánh, union tối đa 60 | 30 sau fusion, 15+15 | Recall cao hơn. Đổi lại reranker phải chấm nhiều passage hơn. |

### 1.2 Tokenizer tiếng Việt (`src/rag_app/lexical.py`)

```python
def vi_tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    syllables = re.findall(r"\w+", text)          # \w là Unicode-aware: giữ nguyên dấu tiếng Việt
    bigrams = [f"{a}_{b}" for a, b in zip(syllables, syllables[1:])]
    return syllables + bigrams
```

- **Giữ dấu.** Bỏ dấu sẽ gộp nhiều từ khác nghĩa (`ma/mà/má/mã`). Query không dấu sẽ khớp kém ở nhánh BM25, nhưng nhánh dense vẫn bù được một phần.
- **Không dùng stopword list.** IDF đã tự giảm trọng số cho âm tiết phổ biến. Danh sách stopword tiếng Việt dễ xóa nhầm âm tiết có nghĩa trong từ ghép.
- Số và mã (`1956`, `iso`, `9001`) được giữ thành token, vì đây là thế mạnh của BM25 so với dense.
- Văn bản index cho BM25 là `heading_path + "\n\n" + text`, nhất quán với văn bản dùng để embedding khi `embed_with_heading=True`. Giá trị `embed_with_heading` được đọc từ `manifest.json` của index, không đọc từ `Settings`.
- Bigram nối hai âm tiết liền kề cả khi chúng cách nhau bởi dấu câu. Nhiễu này nhỏ và chấp nhận được.

### 1.3 BM25 index

```python
class BM25Index:
    def __init__(self, chunks, *, embed_with_heading=True, k1=1.5, b=0.75): ...
        # corpus_tokens[i] ứng với chunks[i]  ->  cùng chỉ số với VectorIndex.chunks
        # self.bm25 = bm25s.BM25(k1=k1, b=b); self.bm25.index(corpus_tokens, show_progress=False)
    def scores(self, query, *, document_ids=None) -> np.ndarray   # shape (n_chunks,)
    def search(self, query, top_k, *, document_ids=None) -> list[tuple[int, float]]
```

- `scores()` gọi `bm25.get_scores(tokens)`, trả điểm cho **toàn bộ** corpus. Bước fusion dùng vector này để lấy điểm BM25 của cả các chunk chỉ do nhánh dense tìm ra.
- Token của query không có trong vocab bị loại trước khi chấm điểm. Nếu không còn token nào, nhánh BM25 trả rỗng (ví dụ query toàn ký tự đặc biệt).
- Lọc `document_ids` bằng `weight_mask` (0/1 theo từng chunk) của `get_scores`.
- `search()` chỉ trả chunk có điểm > 0. Chunk không chung token nào với query không được coi là hit BM25.
- Index nằm trong RAM và được build trong constructor của `Retriever`, tức lúc API khởi động và sau mỗi lần upload. CLI ingest chỉ ghi index dense.

### 1.4 Dense branch

Giữ nguyên `VectorIndex.search(qvec, 30, document_ids=...)`. Thêm một phương thức để lấy điểm cosine của chunk mà nhánh dense không trả về:

```python
def dense_scores(self, qvec, indices) -> dict[int, float]
    # Chroma: collection.get(ids=[...], include=["embeddings"]) rồi tích vô hướng (vector đã chuẩn hóa)
    # Legacy: self.embeddings[indices] @ qvec
```

### 1.5 Fusion

Gọi `U` là union các chỉ số chunk từ hai nhánh (|U| ≤ 60).

1. **Bổ sung điểm còn thiếu.** Với mỗi chunk trong `U`, lấy đủ cả `dense(c)` và `bm25(c)`: điểm BM25 lấy từ vector `scores()`, điểm dense còn thiếu tính bằng `dense_scores()`. Cách này tránh việc gán 0 cho chunk chỉ có ở một nhánh, vốn làm thiên lệch kết quả.
2. **Min-max trong phạm vi `U`**, tách riêng từng nhánh:
   `norm(x) = (x − min) / (max − min)`. Nếu `max − min < 1e-9` thì `norm = 1.0` khi `max > 0`, ngược lại `0.0`.
3. `fused(c) = alpha · norm_dense(c) + (1 − alpha) · norm_bm25(c)`. Mặc định `alpha = 0.5`.
4. Sắp xếp theo `fused` giảm dần. Khi bằng điểm, chunk có chỉ số nhỏ hơn đứng trước (kết quả xác định).

Mỗi `RetrievedChunk` mang thêm `dense_score`, `bm25_score`, `fused_score` để debug và đánh giá.

> **Lưu ý.** Với ngân sách "30 mỗi nhánh", **toàn bộ** `U` đều được đưa sang bước mở rộng và rerank. Vì vậy `alpha` chỉ ảnh hưởng đến (a) thứ tự khi reranker tắt hoặc lỗi, và (b) chunk nào được giữ khi bước mở rộng phải cắt bớt vì vượt ngân sách. Nó **không** ảnh hưởng đến tập ứng viên mà reranker nhìn thấy.

### 1.6 Cấu hình mới (`Settings`, prefix `RAG_`)

| Biến | Mặc định | Ý nghĩa |
|---|---:|---|
| `RETRIEVAL_MODE` | `hybrid` | `dense` \| `hybrid` |
| `DENSE_CANDIDATES` | 30 | top-k nhánh dense |
| `BM25_CANDIDATES` | 30 | top-k nhánh BM25 |
| `HYBRID_ALPHA` | 0.5 | trọng số nhánh dense trong fusion |
| `BM25_K1` / `BM25_B` | 1.5 / 0.75 | tham số BM25 |

Dependency mới: `bm25s` (kéo theo `scipy`).

---

## Phần 2. Mở rộng ngữ cảnh và lọc trùng

### 2.1 Quyết định

| Hạng mục | Lựa chọn | Phương án đã loại | Lý do |
|---|---|---|---|
| Định nghĩa "mở rộng" | Lân cận ±N (mặc định N = 1, request cho phép 0–2) qua `prev_link`/`next_link`, trong cùng document | Section cùng heading, parent lúc ingest, heading cấp trên | Đơn giản, kích thước dễ đoán, không phải ingest lại hay sửa `md_chunker`. |
| Đơn vị đưa vào reranker | **Cửa sổ** liền mạch (hit + lân cận), các cửa sổ rời nhau | Từng chunk riêng, chấm chunk rồi trả cửa sổ | Reranker chấm đúng đoạn sẽ gửi cho LLM. Ít passage hơn nên nhanh hơn. Bỏ trùng có sẵn trong thiết kế. |
| Trần token mỗi cửa sổ | 512 (tiktoken, cùng bộ đếm với chunker) | 256, 1024 | Vừa với hầu hết cross-encoder. Median chunk 90 token nên cửa sổ ±1 thường vừa. |
| Lọc trùng nội dung | Trùng chính xác sau khi chuẩn hóa text | Gần trùng (Jaccard/cosine), không lọc | Rẻ và không loại nhầm các điều khoản chỉ khác con số. |

Số liệu index hiện tại (để đối chiếu): 1779 chunk, median 90 token, p90 310, max 990.

> **Rủi ro đã chấp nhận.** Lân cận ±1 có thể vượt qua ranh giới heading và kéo theo phần đầu hoặc cuối của mục khác. Reranker chấm cả cửa sổ nên đoạn lạc đề chỉ làm giảm điểm một chút. Nếu eval cho thấy vấn đề này đáng kể, có thể thêm điều kiện "lân cận phải cùng `heading_path`" bằng một cờ cấu hình.

### 2.2 Lọc trùng nội dung (trước khi mở rộng)

```python
def content_key(chunk) -> str:
    t = unicodedata.normalize("NFC", chunk.text).lower()
    return sha1(" ".join(t.split()).encode()).hexdigest()
```

- Duyệt các ứng viên theo `fused_score` giảm dần. Ứng viên có `content_key` đã gặp thì bị loại; chunk có điểm cao hơn được giữ.
- Tập key đã dùng cũng áp dụng cho lân cận: lân cận trùng nội dung với chunk đã có trong một cửa sổ nào đó thì không được thêm.
- Bỏ trùng theo `chunk_id` vẫn diễn ra như trước (union ở phần 1 đã đảm bảo).

### 2.3 Xây cửa sổ (greedy theo `fused_score`, các cửa sổ rời nhau)

```text
used = {}                      # chunk_id -> window
for hit in candidates (fused giảm dần, đã lọc trùng):
    if hit.chunk_id in used:   # hit đã nằm trong cửa sổ của một hit mạnh hơn (làm lân cận)
        used[hit].add_hit(hit) # cửa sổ đó có thêm một hit, điểm hit = max
        continue
    window = [hit]             # hit luôn được giữ, kể cả khi riêng nó > 512 token
    neighbors = [prev, next] cùng document_id, chưa có trong used, không trùng content_key
    for n in sorted(neighbors, key=n_tokens):          # thêm chunk nhỏ trước để vừa được nhiều nhất
        if tokens(window) + n.n_tokens <= EXPAND_MAX_TOKENS: window.add(n)
    mark mọi chunk trong window là used
```

Tính chất của kết quả:

- **Không chunk nào xuất hiện hai lần.** Các cửa sổ rời nhau và mỗi cửa sổ liền mạch theo offset, vì lân cận luôn kề trực tiếp với hit.
- Một cửa sổ có thể chứa nhiều hit, ví dụ khi hai chunk liền kề cùng được tìm thấy. Điểm `dense/bm25/fused` của cửa sổ là giá trị **max** trên các hit của nó.
- Thứ tự greedy dựa trên `fused_score`, nên `alpha` (phần 1) quyết định hit nào "giành" một chunk lân cận khi hai cửa sổ tranh nhau.
- Số cửa sổ ≤ số ứng viên sau lọc trùng (≤ 60), thường ít hơn vì các hit liền kề tự gộp vào nhau.

### 2.4 Cấu trúc dữ liệu

```python
@dataclass
class ContextWindow:
    document_id: str
    chunks: list[Chunk]          # sắp theo start_offset, liền mạch
    hit_ids: set[str]            # chunk_id nào là hit của retrieval
    dense_score: float | None
    bm25_score: float | None
    fused_score: float
    rerank_score: float | None = None

    @property
    def text(self) -> str: ...           # nối text các chunk (= đúng lát cắt body vì offset liền nhau)
    @property
    def rerank_text(self) -> str: ...    # heading_path của hit mạnh nhất + "\n\n" + text
    @property
    def n_tokens(self) -> int: ...
```

### 2.5 Cấu hình mới

| Biến | Mặc định | Ý nghĩa |
|---|---:|---|
| `EXPAND_NEIGHBORS` | 1 | số chunk lân cận mỗi phía (0 = không mở rộng) |
| `EXPAND_MAX_TOKENS` | 512 | trần token một cửa sổ (hit luôn được giữ) |
| `DEDUP_CONTENT` | `true` | bật/tắt lọc trùng theo text chuẩn hóa |

## Phần 3. Rerank bằng cross-encoder

### 3.1 Quyết định

| Hạng mục | Lựa chọn | Phương án đã loại | Lý do |
|---|---|---|---|
| Model | `BAAI/bge-reranker-v2-m3` (đổi được qua `RAG_RERANKER_MODEL`) | mMiniLM-L12, Vietnamese_Reranker | Ưu tiên chất lượng. Đa ngôn ngữ mạnh, license Apache-2.0, corpus có cả tiếng Việt và tiếng Anh. |
| Chọn context cho LLM | top_n cửa sổ (`top_k` của request) **và** ngân sách `max_context_tokens` | Chỉ theo ngân sách token, cắt động theo delta | Dễ hiểu, nhất quán với API hiện tại. |
| Ngưỡng tuyệt đối | Có (`RERANK_MIN_SCORE`), **mặc định tắt** | Bật sẵn, không có | Ngưỡng phụ thuộc model. Chỉ bật sau khi đo trên golden set. |
| API | 1 `SourceItem` = 1 cửa sổ, tương thích ngược, thêm field | Phẳng hóa theo chunk, schema mới | Frontend và client cũ vẫn chạy. `[Sn]` ứng với một cửa sổ. |

> **Rủi ro latency đã biết.** Máy hiện tại chỉ có CPU. bge-reranker-v2-m3 (568M, khoảng 2.2 GB) chấm tới khoảng 60 cửa sổ × 512 token có thể mất cỡ **5–20 giây** cho mỗi query. Con số sẽ được đo lại khi code. Các nút điều chỉnh: `RERANK_MAX_CANDIDATES` (chỉ rerank N cửa sổ đầu theo `fused_score`), `RERANK_MAX_LENGTH`, `RERANK_BATCH_SIZE`. Có thể đổi sang `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` mà không phải sửa code.

### 3.2 Module `src/rag_app/reranker.py`

```python
class Reranker:
    def __init__(self, model_name, *, device=None, max_length=512, batch_size=16):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, max_length=max_length, device=device)
        # num_labels=1 nên predict() mặc định áp sigmoid: điểm nằm trong [0, 1]
    def score(self, query: str, passages: list[str]) -> list[float]:
        return self.model.predict([(query, p) for p in passages],
                                  batch_size=self.batch_size, show_progress_bar=False).tolist()
```

- Passage là `window.rerank_text` (heading_path của hit mạnh nhất + text cửa sổ). Phần vượt `max_length` token của model bị cắt. Trần 512 tiktoken ở phần 2 giúp hạn chế việc này. Tokenizer của bge (XLM-R) thường tốn ít token hơn tiktoken cho tiếng Việt, nên phần bị cắt hiếm khi xảy ra.
- Model được nạp **một lần lúc startup** và chạy warm-up với một cặp giả để query đầu tiên không bị chậm. Lời gọi chạy trong `run_in_threadpool` để không chặn event loop.
- Model không nạp được lúc startup: log lỗi, chạy tiếp không rerank, response có warning `reranker_unavailable`.
- Lỗi khi chấm ở một request: dùng thứ tự `fused_score`, warning `rerank_failed`.

### 3.3 Chọn context sau rerank

```text
windows = sorted(windows, key=rerank_score desc, tie -> fused_score desc)
if reranked and min_rerank_score is not None and min_rerank_score > 0:   # ≤ 0 = tắt ngưỡng
    windows = [w for w in windows if w.rerank_score is not None and w.rerank_score >= min_rerank_score]
selected = []
for w in windows[:top_k]:
    if selected and tokens(selected) + w.n_tokens > max_context_tokens: break
    selected.append(w)          # cửa sổ đầu tiên luôn được giữ (như hành vi hiện tại)
```

- Còn cửa sổ trước khi lọc ngưỡng nhưng không còn sau khi lọc: `answer_status = "no_context"`, warning `below_rerank_threshold`, không gọi LLM.
- `generate=false` (retrieval-only): trả về `windows[:top_k]`, áp ngưỡng nhưng không áp ngân sách token.

### 3.4 Cấu hình mới

| Biến | Mặc định | Ý nghĩa |
|---|---:|---|
| `RERANKER_ENABLED` | `true` | bật/tắt toàn bộ bước rerank |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | tên model CrossEncoder bất kỳ |
| `RERANKER_DEVICE` | `null` (tự chọn) | `cpu`, `cuda`, ... |
| `RERANK_MAX_LENGTH` | 512 | max token phía model |
| `RERANK_BATCH_SIZE` | 16 | batch khi predict |
| `RERANK_MAX_CANDIDATES` | 0 | 0 = rerank toàn bộ cửa sổ; N > 0 = chỉ N cửa sổ đầu theo `fused_score` |
| `RERANK_MIN_SCORE` | `null` | ngưỡng tuyệt đối (sigmoid 0–1); `null` = tắt |

---

## Phần 4. Tích hợp và thay đổi API

### 4.1 Luồng trong `Retriever` / `RagService`

```text
Retriever.retrieve(query, document_ids, expand_neighbors, ...) -> list[ContextWindow]
    hybrid_candidates()   # phần 1
    dedup_content()       # phần 2.2
    build_windows()       # phần 2.3
    rerank()              # phần 3 (nếu bật)
RagService.answer()
    select_context()      # phần 3.3
    build_messages()      # [S1].. ứng với cửa sổ; text = window.text
```

`build_messages` trong `prompt.py` đổi từ `item.chunk.text` sang `window.text` và `window.heading_path`. Nội dung prompt giữ nguyên.

### 4.2 `QueryRequest` (tương thích ngược, chỉ thêm field)

| Trường | Thay đổi |
|---|---|
| `top_k` | Giữ nguyên (1–20, mặc định 5), giờ là **số cửa sổ** tối đa sau rerank |
| `expand_neighbors` | Mặc định đổi từ `0` sang `null` (= `RAG_EXPAND_NEIGHBORS`, tức 1). Vẫn giới hạn 0–2. Trần token vẫn áp dụng |
| `min_score` | Giữ nghĩa cosine. Chỉ lọc ứng viên của **nhánh dense**, không lọc hit BM25 |
| `retrieval_mode` | **Mới**, `"dense" \| "hybrid" \| null` (null = cấu hình) |
| `rerank` | **Mới**, `bool \| null`, tắt/bật rerank theo request |
| `min_rerank_score` | **Mới**, `float 0–1 \| null`, ghi đè `RAG_RERANK_MIN_SCORE` |

### 4.3 `SourceItem` (1 item = 1 cửa sổ)

| Trường | Giá trị |
|---|---|
| `role` | `"hit"` (giữ literal cũ; `"neighbor"` không còn được trả) |
| `score` | `rerank_score` nếu đã rerank, ngược lại `fused_score` (dense mode: cosine) |
| `chunk_id`, `short_id`, `section`, `heading_path`, `hierarchy_level`, `page_number` | lấy theo **hit mạnh nhất** trong cửa sổ |
| `start_offset`, `end_offset`, `n_tokens`, `text` | tính trên **toàn cửa sổ** |
| `chunk_ids`, `hit_chunk_ids` | **Mới**: mọi chunk trong cửa sổ / các chunk là hit |
| `dense_score`, `bm25_score`, `fused_score`, `rerank_score` | **Mới**, nullable |

`QueryResponse` thêm `retrieval_mode`, `reranker_model`. `Timing` thêm `rerank_ms`, có thể null.

### 4.4 Rebuild index

BM25 index được build cùng chỗ tạo `Retriever`: startup và API upload. CLI ingest không tạo `Retriever`. Reranker không phụ thuộc index nên được nạp một lần và dùng lại khi rebuild.

### 4.5 File thay đổi

| File | Thay đổi |
|---|---|
| `src/rag_app/lexical.py` | **Mới**: `vi_tokenize`, `BM25Index` |
| `src/rag_app/reranker.py` | **Mới**: `Reranker` |
| `src/rag_app/windows.py`, `src/rag_app/selection.py` | **Mới**: lọc trùng, `ContextWindow`, `build_windows`, `select_windows` (spec bước 2) |
| `src/rag_app/retriever.py` | Hybrid, fusion, gọi xây cửa sổ và rerank. Trả `RetrievalResult` chứa `ContextWindow` |
| `src/rag_app/index_store.py` | Thêm `dense_scores()` |
| `src/rag_app/service.py`, `prompt.py` | Chọn context theo cửa sổ, `rerank_ms` |
| `src/rag_app/settings.py`, `.env.example` | Biến cấu hình mới |
| `src/api/schemas.py`, `src/api/http_api.py` | Field mới, nạp reranker lúc startup |
| `requirements.txt` | `bm25s` |
| `docs/PIPELINE.md`, `docs/API.md`, `README.md` | Cập nhật mô tả |
| `tests/` | Unit test (xem 4.6) |

### 4.6 Kiểm thử và đánh giá

Unit test, không cần tải model (dùng embedder và reranker giả):

- `vi_tokenize`: NFC, giữ dấu, bigram, số.
- `BM25Index`: lọc `document_ids`, query toàn token lạ trả rỗng, chỉ số khớp với `chunks`.
- Fusion: điểm thiếu được bổ sung, min-max khi `max == min`, thứ tự xác định khi bằng điểm.
- Cửa sổ: không chunk nào lặp lại, hit lớn hơn 512 vẫn được giữ, lân cận khác document bị loại, hit nằm trong cửa sổ có sẵn được gộp vào.
- Lọc trùng nội dung: giữ chunk có `fused_score` cao hơn.
- Chọn context: `top_k`, ngân sách token, ngưỡng dẫn tới `no_context`.
- Reranker lỗi hoặc không nạp được: fallback kèm warning.

Đánh giá chất lượng: chạy `src/eval/golden.jsonl` với ba cấu hình `dense`, `hybrid`, `hybrid + rerank`. So sánh hit@k/MRR và latency, rồi dùng kết quả để chọn `HYBRID_ALPHA` và `RERANK_MIN_SCORE`.
