# Bước 2. Lọc trùng nội dung, cửa sổ ngữ cảnh và chọn context

**Phụ thuộc:** bước 1. **Thiết kế:** [HYBRID_RERANK.md, phần 2](../../HYBRID_RERANK.md#phần-2-mở-rộng-ngữ-cảnh-và-lọc-trùng). **API công khai:** schema không đổi. Mỗi phần tử `sources` giờ là một **cửa sổ** và `role` luôn là `"hit"`.

## Mục tiêu

Thay cách "hit + neighbor phẳng" bằng các cửa sổ liền mạch, rời nhau, không chứa chunk lặp. Cửa sổ là đơn vị được rerank (bước 3), được gửi cho LLM và được trả trong `sources`. Bước này cũng tách phần chọn context thành một hàm thuần dùng chung cho service và eval.

## Phạm vi

| Có | Không |
|---|---|
| `src/rag_app/windows.py` (mới): `content_key`, `dedup_candidates`, `ContextWindow`, `build_windows` | Rerank (bước 3) |
| `src/rag_app/selection.py` (mới): `select_windows` | Field `chunk_ids`, `hit_chunk_ids`, các field điểm trong `SourceItem` (bước 4) |
| `RetrievalResult`; `Retriever.retrieve()` trả cửa sổ | Đổi mặc định `expand_neighbors` của request (bước 4) |
| `RagService`, `prompt.build_messages` dùng cửa sổ | |
| Cấu hình `RAG_EXPAND_NEIGHBORS`, `RAG_EXPAND_MAX_TOKENS`, `RAG_DEDUP_CONTENT` | |

## 2.1 Lọc trùng nội dung

```python
def content_key(chunk) -> str:
    t = unicodedata.normalize("NFC", chunk.text).lower()
    return sha1(" ".join(t.split()).encode("utf-8")).hexdigest()

def dedup_candidates(cands: list[Candidate], chunks, enabled: bool) -> tuple[list[Candidate], dict[str, str]]
```

- Duyệt `cands` theo thứ tự đã sắp (fused giảm dần). Ứng viên có key đã gặp bị loại, nên ứng viên điểm cao hơn được giữ.
- Trả về danh sách còn lại và `used_keys: dict[content_key, chunk_id]` của các ứng viên được giữ. Ánh xạ này tiếp tục được dùng khi thêm lân cận ở 2.2.
- `enabled=False` (`RAG_DEDUP_CONTENT=false`): không loại ứng viên nào; `used_keys` rỗng và không được kiểm tra ở 2.2.

## 2.2 Xây cửa sổ

```python
def build_windows(cands, index, *, neighbors: int, max_tokens: int, used_keys: dict[str, str]) -> list[ContextWindow]
```

Thuật toán greedy theo thứ tự `cands` (fused giảm dần):

```text
owner = {}                                  # chunk_id -> ContextWindow
for c in cands:
    chunk = index.get(c.index)
    if chunk.chunk_id in owner:             # đã nằm trong cửa sổ của hit mạnh hơn
        owner[chunk.chunk_id].merge_hit(chunk, c)   # thêm vào hit_ids, điểm = max; KHÔNG mở rộng thêm
        continue
    w = ContextWindow.from_hit(chunk, c)    # hit luôn được giữ, kể cả khi n_tokens > max_tokens
    for side in ("prev_link", "next_link"):
        frontier[side] = chunk              # điểm mép của cửa sổ về phía này
    for dist in 1..neighbors:               # gần trước, xa sau
        options = []
        for side in còn mở:
            n = index.get_by_chunk_id(getattr(frontier[side], side))
            nếu n is None, khác document_id, đã có trong owner,
               hoặc (content_key(n) ∈ used_keys và used_keys[content_key(n)] != n.chunk_id):      # trùng nội dung với chunk KHÁC
                đóng side; continue
            options.append((side, n))
        for side, n in sorted(options, key=lambda o: (o[1].n_tokens, o[0] != "prev_link")):   # nhỏ trước; bằng nhau thì prev trước
            if w.n_tokens + n.n_tokens <= max_tokens: w.add(n); frontier[side] = n; used_keys.setdefault(content_key(n), n.chunk_id)
            else: đóng side
    for ch in w.chunks: owner[ch.chunk_id] = w
windows = theo thứ tự tạo (= thứ tự hit mạnh nhất của mỗi cửa sổ)
```

- Lân cận ở khoảng cách 2 chỉ được thêm khi lân cận ở khoảng cách 1 cùng phía đã được thêm. Nhờ vậy cửa sổ luôn liền mạch.
- `used_keys` ánh xạ key về **chunk sở hữu nó**. Lân cận bị chặn khi nội dung của nó trùng với một chunk *khác* đã dùng. Nếu lân cận chính là một hit (cùng `chunk_id`), nó vẫn được thêm, và khi duyệt tới, hit đó được gộp vào cửa sổ này (`merge_hit`). Đây là cách hai hit liền kề tự gộp vào nhau. Khi `RAG_DEDUP_CONTENT=false` thì bỏ qua điều kiện nội dung.
- `neighbors = 0`: mỗi cửa sổ gồm hit và các hit khác bị gộp vào. Thực tế không gộp được gì, vì không có lân cận nào được thêm.
- `n_tokens` của cửa sổ bằng tổng `chunk.n_tokens` (bộ đếm tiktoken của chunker). Không đếm lại token.

**Bất biến** (đều phải có test):

1. Không `chunk_id` nào xuất hiện trong hai cửa sổ.
2. Các chunk trong một cửa sổ cùng `document_id` và liên tiếp theo `next_link`.
3. Mỗi cửa sổ chứa ít nhất một hit. Hit tạo cửa sổ luôn có mặt.
4. `n_tokens ≤ max_tokens`, trừ khi riêng hit tạo cửa sổ đã vượt.
5. Thứ tự cửa sổ là xác định.

## 2.3 `ContextWindow` và `RetrievalResult`

```python
@dataclass
class ContextWindow:
    document_id: str
    chunks: list[Chunk]               # theo start_offset, liền mạch theo link
    hit_ids: list[str]                # theo thứ tự fused giảm dần; hit_ids[0] = hit mạnh nhất
    dense_score: float | None         # max trên các hit (None nếu mọi hit đều None)
    bm25_score: float | None
    fused_score: float
    rerank_score: float | None = None # bước 3

    lead: Chunk                       # property: chunk của hit_ids[0]
    text: str                         # property, xem dưới
    rerank_text: str                  # property: (lead.heading_path + "\n\n" nếu có) + text
    n_tokens: int                     # property: tổng n_tokens
    start_offset / end_offset: int    # chunks[0].start_offset / chunks[-1].end_offset

@dataclass
class RetrievalResult:
    windows: list[ContextWindow]      # TẤT CẢ cửa sổ, đã sắp; chưa cắt top_k
    mode: Literal["dense", "hybrid"]
    reranked: bool = False            # bước 3
    reranker_model: str | None = None # bước 3
    warnings: list[str] = field(default_factory=list)
    retrieve_ms: float = 0.0
    rerank_ms: float | None = None    # bước 3
```

**`text`** nối các chunk theo thứ tự. Giữa chunk i và i+1 không thêm gì nếu `chunks[i].end_offset == chunks[i+1].start_offset`, ngược lại thêm `"\n\n"`. Chunker cắt `body[start:end]` theo span nên offset giữa hai span có thể không liền nhau. Vì vậy `text` **không bảo đảm** bằng đúng `body[start_offset:end_offset]`, và tài liệu không được khẳng định như vậy.

Ở bước 2, `windows` được sắp theo `fused_score` giảm dần. Bằng điểm thì chỉ số chunk nhỏ nhất của `lead` đứng trước. Đây chính là thứ tự tạo cửa sổ.

## 2.4 `Retriever.retrieve()`

```python
def retrieve(self, query, *, top_k, document_ids=None, min_score=None,
             expand_neighbors: int | None = None) -> RetrievalResult
```

1. `cands = self.candidates(...)` (bước 1).
2. `dedup_candidates(cands, …, enabled=settings.dedup_content)`.
3. `build_windows(…, neighbors=expand_neighbors if expand_neighbors is not None else settings.expand_neighbors, max_tokens=settings.expand_max_tokens)`.
4. Trả `RetrievalResult` với `retrieve_ms` đo bên trong hàm.

Ở bước này request vẫn gửi `expand_neighbors` mặc định 0, nên hành vi mặc định của API là "mỗi cửa sổ = 1 hit". `RAG_EXPAND_NEIGHBORS` chỉ có tác dụng khi caller truyền `None`, như eval ở bước này và API từ bước 4.

## 2.5 `select_windows` (hàm thuần, `src/rag_app/selection.py`)

```python
def select_windows(windows, *, top_k: int, max_context_tokens: int | None) -> list[ContextWindow]
```

- Lấy `windows[:top_k]`.
- Nếu `max_context_tokens` khác `None`: thêm dần theo thứ tự, dừng ở cửa sổ đầu tiên làm vượt ngân sách. Cửa sổ đầu tiên luôn được giữ.
- Bước 3 thêm tham số ngưỡng rerank vào hàm này.

## 2.6 `RagService` và prompt

- `generate=true` và có LLM: `selected = select_windows(result.windows, top_k=req.top_k, max_context_tokens=settings.max_context_tokens)`, rồi gọi LLM.
- Trường hợp còn lại (retrieval-only): `selected = select_windows(..., max_context_tokens=None)`.
- `answer_status` giữ nguyên quy tắc hiện tại: `no_context` khi `result.windows` rỗng.
- `build_messages(query, windows)`: `[S{i}] ({w.lead.heading_path})\n{w.text}`. **Nội dung system prompt giữ nguyên.**
- Ánh xạ `SourceItem` (schema cũ):

| Field | Giá trị |
|---|---|
| `role` | `"hit"` |
| `score` | `w.fused_score` (bước 3 đổi thành `rerank_score` nếu có) |
| `chunk_id`, `short_id`, `section`, `heading_path`, `hierarchy_level`, `page_number` | từ `w.lead` |
| `document_id` | `w.document_id` |
| `start_offset`, `end_offset`, `n_tokens`, `text` | của cả cửa sổ (`text` là `None` khi `include_context_text=false`) |

- `timing_ms.retrieve_ms = result.retrieve_ms`.

## 2.7 Cấu hình

| Biến | Kiểu | Mặc định | Ràng buộc |
|---|---|---:|---|
| `RAG_EXPAND_NEIGHBORS` | int | 1 | 0–2 |
| `RAG_EXPAND_MAX_TOKENS` | int | 512 | 64–4096 |
| `RAG_DEDUP_CONTENT` | bool | `true` | |

## Test (`tests/test_windows.py`, `tests/test_selection.py`, `tests/test_service.py`)

- Lọc trùng: hai chunk khác `chunk_id` nhưng cùng text (khác hoa thường hoặc khoảng trắng) thì chỉ giữ ứng viên có fused cao hơn; `enabled=False` giữ cả hai.
- Cửa sổ:
  - Hai hit liền kề gộp thành một cửa sổ có hai `hit_ids`, điểm là max.
  - Hit > 512 token vẫn được giữ và không có lân cận.
  - Lân cận khác document không được thêm.
  - Lân cận trùng nội dung với hit khác không được thêm.
  - `neighbors=2` không nhảy cóc qua lân cận bị loại.
  - Lân cận nhỏ được ưu tiên khi ngân sách chỉ đủ cho một phía.
  - Cả năm bất biến ở 2.2.
- `text`: nối trực tiếp khi offset liền nhau, thêm `"\n\n"` khi có khoảng trống.
- `select_windows`: cắt `top_k`; ngân sách token; cửa sổ đầu lớn hơn ngân sách vẫn được giữ.
- Service (`FakeEmbedder`, LLM giả trả `"… [S1] [S9]"`): `sources` khớp với cửa sổ đã chọn; `cited_ranks == [1]`; không `chunk_id` nào lặp lại giữa các `sources`.

## Tiêu chí chấp nhận

- [ ] Test xanh. `test_retriever_dense.py` của bước 0 được cập nhật theo đầu ra mới, với cùng ý nghĩa: không lặp chunk.
- [ ] Đã lưu eval `02_hybrid_n0.json`, `02_hybrid_n1.json`, `02_hybrid_n2.json` (`--expand-neighbors`). Chỉ số theo cửa sổ được định nghĩa ở bước 0, mục 0.3.
- [ ] Đã ghi phân bố `n_tokens` của cửa sổ (min/median/p90/max) với `n = 1` trong kết quả eval, để kiểm tra giả định "cửa sổ ±1 thường vừa 512".
- [ ] Frontend (`src/frontend/app.js`) vẫn hiển thị đúng. Frontend chỉ đọc `rank`, `document_id` và `text`, nên không cần sửa.

## Tài liệu cần cập nhật

- `docs/PIPELINE.md`: mục 3 (cửa sổ thay cho neighbor phẳng), mục 4 (ngân sách token theo cửa sổ, `[Sn]` ứng với một cửa sổ), bảng phạm vi (thêm dòng "Cửa sổ ngữ cảnh rời nhau, lọc trùng nội dung").
- `docs/API.md`: một source là một cửa sổ; `role` luôn là `hit`; offset bao toàn cửa sổ; text có thể chèn `"\n\n"` giữa các chunk.
- `docs/RAG_METHODS.md`: mục "Retrieval và context".
- `.env.example`: các biến mới.
