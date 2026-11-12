# Hướng dẫn Coding Agent: Markdown Header-Hierarchy Chunker cho GraphRAG

> **Vai trò của file này:** đây là spec + hướng dẫn làm từng bước cho coding agent. Mỗi phần có 4 mục: **Quyết định** (làm gì), **Lý do** (đánh giá trade-off), **Pitfall** (bẫy cần tránh), **Acceptance** (cách tự kiểm tra xong chưa). Làm đúng thứ tự, phần nào chưa pass Acceptance thì không sang phần sau.
>
> **Nguyên tắc chung:** tự suy luận từ spec, KHÔNG hỏi lại. Gặp điểm mơ hồ thì chọn theo quyết định ghi trong file này và ghi lại vào docstring/README. Deliverable phải **chạy được end-to-end**, không để TODO/stub.

---

## 0. Phạm vi

**Input:** 1 file Markdown (đã flatten table, đã bỏ code block), có thể có YAML frontmatter.
**Output:** `list[Chunk]` (dataclass), export được ra JSONL.

**Làm:** parse frontmatter → parse header tree → merge chunk nhỏ → semantic split chunk lớn → gán id/link/offset/metadata → placeholder GraphRAG.
**KHÔNG làm:** entity/relationship extraction, gọi LLM, xử lý code block/table (đã được xử lý ở bước trước), embedding để index vector DB.

### Cấu trúc project

```
md_chunker/
  __init__.py        # export MarkdownChunker, ChunkerConfig, Chunk
  config.py          # ChunkerConfig (dataclass, frozen)
  models.py          # Chunk, Span (dataclass)
  frontmatter_io.py  # load_document() -> (metadata, body)
  tokenizer.py       # TokenCounter (tiktoken)
  sections.py        # parse_sections() -> list[Span]
  merge.py           # merge_small_spans()
  semantic.py        # SemanticSplitter
  pipeline.py        # MarkdownChunker.chunk()
  io_utils.py        # write_jsonl()
tests/
  test_*.py
  fixtures/sample.md
example.py
requirements.txt
```

**Lý do tách module:** user cần đổi `minLength`, `maxLength`, embedding model dễ dàng → mọi tham số nằm trong `ChunkerConfig`, không hardcode ở chỗ khác.

### `ChunkerConfig`

```python
@dataclass(frozen=True)
class ChunkerConfig:
    min_length: int = 100                  # tokens
    max_length: int = 1000                 # tokens
    encoding_name: str = "cl100k_base"     # tiktoken
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_prefix: str = ""             # vd "passage: " cho họ e5
    embedding_device: str | None = None    # None = auto
    embedding_batch_size: int = 32
    breakpoint_percentile: float = 25.0    # similarity < percentile này => cắt
    sentence_window: int = 1               # gộp ±1 câu khi embed
    allow_merge_top_level_siblings: bool = True
    page_marker_regex: str | None = None   # vd r"<!--\s*page:?\s*(\d+)\s*-->"
    strict_frontmatter: bool = True
```

**Acceptance:** `ChunkerConfig(min_length=50, max_length=500)` đổi hành vi pipeline mà không sửa code nào khác. Validate `0 < min_length < max_length` trong `__post_init__`.

---

## 1. Trích xuất YAML Frontmatter

**Quyết định**
- Dùng `python-frontmatter`: `frontmatter.loads(text)` → `post.metadata` (dict), `post.content` (body).
- Trước khi parse: strip BOM (`\ufeff`), normalize `\r\n` → `\n`.
- `document_id` = `metadata["doc_id"]` nếu có; nếu không thì fallback `sha1(body)[:12]` (hoặc file stem nếu load từ path). Ghi rõ fallback trong docstring.
- Không có frontmatter → `metadata = {}`, body = toàn bộ text.
- `Chunk.metadata` là **bản copy** (`copy.deepcopy`) của toàn bộ dict frontmatter, không phải reference chung.

**Lý do**
- Normalize newline ngay từ đầu để offset ở các bước sau nhất quán trên mọi OS.
- Offset sẽ tính trên **body sau khi bỏ frontmatter** (đã normalize). Ghi rõ điều này trong docstring của `Chunk`. Nếu cần offset trên file gốc, thêm `body_offset_in_file` vào `metadata` hoặc config; mặc định không cần.
- deepcopy để sửa metadata 1 chunk không ảnh hưởng chunk khác.

**Pitfall**
- YAML tự parse `2024-01-05` thành `datetime.date` → `json.dumps` lỗi. Khi export dùng `json.dumps(..., default=str, ensure_ascii=False)`.
- YAML malformed → `python-frontmatter` raise. Nếu `strict_frontmatter=True` thì raise lỗi rõ ràng (kèm tên file); nếu `False` thì log warning, coi như không có metadata nhưng **vẫn phải cắt block `---` ra khỏi body** thủ công, kẻo nó lọt vào chunk đầu tiên.
- Frontmatter không phải dict (vd list) → coi là invalid.
- Tiêu đề tiếng Việt có dấu: luôn mở file với `encoding="utf-8"`.

**Acceptance**
- File có frontmatter đầy đủ → `metadata` đúng, body không còn `---`.
- File không frontmatter → không crash, `metadata == {}`.
- File CRLF + BOM → kết quả giống hệt bản LF.

---

## 2. Token counting

**Quyết định**
- Class `TokenCounter` bọc `tiktoken.get_encoding(config.encoding_name)`, có `count(text) -> int` và `encode/decode` cho hard-split.
- Gọi `encode(text, disallowed_special=())` để text chứa chuỗi như `<|endoftext|>` không làm crash.
- Cache encoding ở cấp instance (không gọi `get_encoding` mỗi lần).

**Lý do (đánh giá)**
- Ngưỡng 100/1000 là theo **tiktoken**, đúng như yêu cầu. Nhưng tiếng Việt tốn token hơn tiếng Anh khá nhiều (nhiều token/từ), nên 1000 tiktoken tokens tiếng Việt ≈ ít từ hơn bạn nghĩ. Ghi chú trong README để user chỉnh ngưỡng nếu cần.
- Tokenizer của embedding model ≠ tiktoken. Với model `max_seq_length` nhỏ (MiniLM 128, nhiều model 512), câu rất dài sẽ bị truncate khi embed → chỉ ảnh hưởng chất lượng similarity, không ảnh hưởng đếm size chunk. Ghi vào docstring `SemanticSplitter`.

**Pitfall:** Đếm token trên text của **chunk cuối cùng sau merge**, không cộng tổng token của các phần (ranh giới ghép có thể đổi số token).

**Acceptance:** `count("")==0`; `count` ổn định (cùng input → cùng output); không crash với text có ký tự đặc biệt/emoji.

---

## 3. Chunking theo Header (Header Hierarchy)

### 3.1 Parse section → `Span`

```python
@dataclass
class Span:
    start: int                 # char offset trong body (inclusive)
    end: int                   # exclusive
    level: int                 # số dấu '#' (1-6); 0 = preamble trước header đầu tiên
    title: str                 # tiêu đề của chính section (rỗng nếu preamble)
    path: tuple[str, ...]      # ("Phần 1", "Mục A")
    n_tokens: int
    merged_titles: list[str]   # các tiêu đề được gộp thêm vào (nếu có)
```

`parent_path` = `path[:-1]`.

**Quyết định: tự parse header, KHÔNG dùng `MarkdownNodeParser` làm lõi.**
Cách làm: duyệt body theo từng dòng (giữ char offset), match ATX heading `^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$`. Mỗi `Span` chạy từ dòng heading đến ngay trước heading kế tiếp (bất kể cấp). Text trước heading đầu tiên → span `level=0` (preamble). Bỏ span rỗng hoàn toàn (whitespace-only, không có heading).

Dùng stack để dựng `path`: khi gặp heading level `L`, pop stack tới khi `stack[-1].level < L`, rồi push.

**Lý do (đánh giá thẳng thắn về lib `llama-index MarkdownNodeParser`)**
- Nó có ích để dựng `header_path` nhưng: (1) không trả `start/end` offset chuẩn trong text gốc, (2) metadata là chuỗi path dạng `/H1/H2/`, không có số cấp thật (heading nhảy cấp kiểu H1→H3 sẽ suy sai), (3) mình cần tree/adjacency để merge chính xác theo luật cha-con, nên đằng nào cũng phải tự cầm span.
- Parser tự viết ~40 dòng, test được, không phụ thuộc version llama-index. Vì tài liệu đã bỏ code block nên risk "`#` trong code" thấp, nhưng vẫn phòng thủ: bỏ qua dòng nằm trong fence ``` / ~~~ nếu còn sót.
- Vẫn **thêm 1 test cross-check tuỳ chọn** (skip nếu chưa cài llama-index): so sánh danh sách `header_path` giữa parser tự viết và `MarkdownNodeParser` trên fixture để bắt lỗi parse.

**Pitfall**
- Heading nhảy cấp (H1 → H3): `path` chỉ chứa các heading thật có mặt (độ dài path ≠ level). `hierarchy_level` lấy theo số `#` thật.
- Tiêu đề chứa `/` làm hỏng `heading_path` dạng `"A/B"`: giữ `heading_path_list` (list) trong `metadata_extra`, và khi join thì giữ nguyên `/` nhưng tài liệu hoá rõ; hoặc replace `/` trong title bằng `∕`. **Chọn:** giữ `heading_path_list` làm nguồn chân lý, `heading_path` chỉ để hiển thị.
- Strip markup thừa trong title (`**bold**`, `[link](url)` → text) khi đưa vào `path`, nhưng KHÔNG sửa text chunk.
- Setext heading (`===`/`---`) → ngoài phạm vi; ghi chú trong README.
- Heading rỗng `#` (không có chữ) → bỏ qua, coi như text thường.

**Acceptance**
- Fixture có H1/H2/H3, heading nhảy cấp, preamble, tiêu đề tiếng Việt → path và level đúng.
- `"".join(body[s.start:s.end] for s in spans)` == `body` (khác whitespace đầu) → spans phủ kín, không chồng.

### 3.2 Merge chunk nhỏ (`< min_length`)

**Quyết định (luật cứng)** — hai span liền kề trong document order `A`, `B` chỉ được merge khi:
1. **Cùng cha:** `A.parent_path == B.parent_path` (anh em cùng cấp), HOẶC
2. **Cha–con:** `A.path == B.parent_path` (A là phần intro của cha, B là con đầu tiên ngay sau nó).

Mọi trường hợp khác = **cấm** (đặc biệt: hai span khác nhánh H1/H2 cha thì không bao giờ ghép).

Thuật toán lặp đến khi không đổi:
```
while True:
    cand = các span có n_tokens < min_length, sắp theo n_tokens tăng dần
    for s in cand:
        neighbors = [prev, next] lọc theo luật cứng
                    VÀ (s.n_tokens + nb.n_tokens) <= max_length
        if neighbors: chọn neighbor có n_tokens nhỏ hơn (hòa => chọn prev); merge; restart loop
    nếu không merge được span nào: break
```
Merge = tạo Span mới với `start=min`, `end=max`, `text = body[start:end]` (vì liền kề nên contiguous), **đếm lại token**.

**Quy tắc đặt nhãn sau merge**
- Cha–con: lấy `path/level/title` của **span con** (cụ thể hơn, chứa phần lớn nội dung).
- Anh em: lấy của **span đứng trước**; tiêu đề của span sau đưa vào `merged_titles` (lưu vào `metadata_extra["merged_headings"]`).

**Lý do (đánh giá)**
- Làm trên danh sách span phẳng theo thứ tự tài liệu giúp luật "liền kề" tự nhiên đúng: một span có con thì phần tử kế của nó chính là con đầu tiên (luật 2), không bao giờ nhảy qua anh em kế tiếp (nên khỏi phải xử lý cây đệ quy).
- Chặn `merged <= max_length` để tránh vòng lặp merge→split vô tận và tránh tạo chunk khổng lồ.
- Ưu tiên neighbor nhỏ hơn để cân bằng kích thước; hòa thì chọn prev để giữ mạch đọc.
- Heading-only cha (vd `# Tiêu đề` rồi ngay `## Mục 1`) sẽ tự gộp vào con đầu tiên → không sinh chunk rác chỉ có 1 dòng tiêu đề.

**Pitfall**
- Con **cuối** nhỏ không thể gộp ngược lên cha (không liền kề, sẽ phá thứ tự đọc) → nó chỉ có thể gộp với anh em liền trước. Nếu đứng một mình không có đường merge hợp lệ thì **giữ nguyên** và gắn `metadata_extra["undersized"] = True`. Không được ép gộp sang nhánh khác.
- `allow_merge_top_level_siblings`: H1 này với H1 kia là "cùng cấp" theo chữ spec nhưng là hai chương khác nhau về ngữ nghĩa. Mặc định `True` (đúng spec), cho tắt qua config. Ghi rõ trong README.
- Preamble (level 0) cho phép gộp vào H1 đầu tiên (path `()` == parent_path của H1).
- Không dùng tổng token cộng dồn, luôn đếm lại.

**Acceptance (property test)**
- Với mọi cặp span bị merge: thoả luật 1 hoặc 2.
- Không chunk nào sau merge vượt `max_length` do merge gây ra.
- Fixture có 2 nhánh H2 khác H1 cha, mỗi nhánh có 1 H3 siêu nhỏ cuối nhánh → H3 nhánh A **không** bao giờ bị gộp với H3 nhánh B.
- Tổng nội dung vẫn phủ kín body.

### 3.3 Tách chunk lớn (`> max_length`) bằng Semantic Chunking

**Quyết định: tự cài `SemanticSplitter` (numpy + sentence-transformers), `chonkie` chỉ là tuỳ chọn.**

Luồng:
```
split_oversized(span) -> list[Span]
  1. atoms = tách thành câu, GIỮ char span trong body
       - tách theo block (dòng trống, dòng bullet/list item là một block riêng, không cắt giữa list item)
       - trong block: tách câu bằng regex (?<=[.!?…])\s+(?=[A-ZÀ-Ỵ0-9"“(\-•]) ; tránh cắt số thập phân, viết tắt phổ biến
  2. nếu số atom < 3 hoặc không có vị trí cắt hợp lý -> fallback packing theo token
  3. embed windowed_text[i] = atoms[i-w .. i+w] (w = sentence_window), normalize_embeddings=True
  4. sim[i] = cosine(emb[i], emb[i+1]) = dot (vì đã normalize)
  5. threshold = np.percentile(sim, breakpoint_percentile); breakpoints = {i | sim[i] < threshold}
  6. gom atoms giữa các breakpoint thành group
  7. ép kích thước:
       - group > max_length -> cắt tiếp tại argmin(sim) trong group (mỗi nửa >= 1 atom), đệ quy
       - 1 atom đơn lẻ > max_length -> hard split theo token window (cắt tại whitespace gần nhất)
       - group < min_length -> gộp vào neighbor có sim cao hơn nếu tổng <= max_length
  8. mỗi group -> Span con: kế thừa path/level/title của span cha, start/end tính từ atoms
```

**Lý do (đánh giá)**
- `chonkie`/`semantic-chunkers` đổi API khá nhiều giữa các version → code dễ gãy. Tự cài ~60 dòng thì kiểm soát được: giữ chính xác offset, ép được hard limit `max_length`, kế thừa `heading_path`. Các lib đó thường không đảm bảo mọi chunk ≤ max theo tiktoken.
- Cửa sổ ±1 câu khi embed làm similarity ổn định hơn (câu ngắn đứng riêng embed khá nhiễu).
- Percentile thay vì ngưỡng cố định vì phân phối similarity phụ thuộc model/domain.
- Model mặc định đa ngôn ngữ để tiếng Việt chạy được. Nếu user đổi sang model tiếng Việt chuyên biệt hoặc BGE-M3, chỉ cần đổi `embedding_model` (và `embedding_prefix` nếu model yêu cầu như họ e5). Agent **không** tự hardcode tên model ở nơi khác.

**Pitfall**
- **Lazy-load model**: chỉ khởi tạo `SentenceTransformer` khi có ít nhất 1 chunk vượt `max_length`. Tài liệu không có chunk lớn thì không được tốn thời gian/RAM load model.
- Chỉ embed từng span lớn riêng lẻ (không embed cả tài liệu), batch theo `embedding_batch_size`.
- Mọi sub-chunk **phải** ≤ `max_length` (hard guarantee, vì đã có bước hard split). Test bắt buộc.
- Sub-chunk phải kế thừa đúng `heading_path`; thêm `metadata_extra`: `parent_section_start`, `sub_index`, `sub_total`.
- Giữ nguyên thứ tự và contiguous: `text == body[start:end]`.
- Không thêm overlap giữa sub-chunk (overlap làm hỏng invariant offset); continuity đã có `prev_link/next_link`.
- Câu giả do flatten table (dòng "Cột A: x; Cột B: y") có thể không có dấu chấm → tách theo dòng trước, tránh một "câu" dài cả bảng.

**Acceptance**
- Fixture có 1 section ~3000 tokens → ra nhiều chunk con, mỗi chunk ≤ `max_length`, đều mang cùng `heading_path`.
- Có thể dùng **fake embedding model** (inject qua tham số/interface `encode()`) để test không cần tải model thật → test chạy nhanh, deterministic.
- Tài liệu không có chunk lớn → không import/load sentence-transformers (test bằng mock đếm số lần khởi tạo).

---

## 4. Data Model `Chunk`

```python
@dataclass
class Chunk:
    # Định danh
    document_id: str
    chunk_id: str                 # UUID (str)
    short_id: str                 # "chk_0001"

    # Nội dung & vị trí
    text: str
    n_tokens: int
    section: str                  # title của section sâu nhất của chunk ("" nếu preamble)
    heading_path: str             # "Phần 1/Mục A"
    hierarchy_level: int          # số '#' của heading anchor; 0 = preamble
    start_offset: int
    end_offset: int
    page_number: int | None

    # Context continuity
    prev_link: str | None         # chunk_id của chunk trước
    next_link: str | None         # chunk_id của chunk sau

    # Metadata từ file
    metadata: dict[str, Any]      # toàn bộ YAML frontmatter

    # GraphRAG placeholders
    entity_ids: list[str] = field(default_factory=list)
    relationship_ids: list[str] = field(default_factory=list)
    covariate_ids: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    summary: str = ""

    # Thông tin phụ (không nằm trong spec, để debug/trace)
    metadata_extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]: ...
```

**Quyết định chi tiết từng field**

| Field | Cách tính | Lý do / lưu ý |
|---|---|---|
| `document_id` | frontmatter `doc_id`, fallback hash body | Mục 1 |
| `chunk_id` | `uuid5(NAMESPACE_URL, f"{document_id}/{index}/{sha1(text)}")` → str | Spec yêu cầu UUID; dùng **uuid5 deterministic** thay vì uuid4 để chạy lại cùng tài liệu ra cùng id (idempotent khi re-ingest vào graph/vector DB). Index vào hash để 2 chunk text trùng nhau vẫn khác id |
| `short_id` | `f"chk_{i+1:04d}"` theo thứ tự cuối cùng | Gán **sau** khi merge+split xong, nếu không sẽ bị lệch số. Tài liệu > 9999 chunk thì tự nới `:04d` thành đủ rộng |
| `text` | `body[start:end].strip()` (điều chỉnh start/end theo phần đã strip) | Giữ cả dòng heading trong text (có ích cho embed). Strip để không có khoảng trắng thừa nhưng offset phải khớp |
| `n_tokens` | `TokenCounter.count(text)` | Đếm trên text cuối |
| `section` | `path[-1]` hoặc `""` | Spec: tên section |
| `heading_path` | `"/".join(path)` | Source of truth là `metadata_extra["heading_path_list"]` |
| `hierarchy_level` | số `#` thật của anchor | Preamble = 0 |
| `start_offset/end_offset` | char offset trong body | **Invariant:** `body[start:end] == text` |
| `page_number` | xem dưới | `None` nếu không có marker |
| `prev_link/next_link` | `chunk_id` của chunk kề (None ở đầu/cuối) | Dùng UUID để ổn định khi đổi cách đánh `short_id`; kiểm tra chuỗi liên kết hai chiều |
| `metadata` | deepcopy frontmatter | Mục 1 |
| placeholders | `field(default_factory=list)`, `summary=""` | **Không** dùng `[]` làm default trực tiếp (shared mutable) |

**`page_number`:** nếu `config.page_marker_regex` có giá trị, quét toàn body lấy các marker + offset, page của chunk = marker gần nhất có `offset <= start_offset` (chunk trước marker đầu tiên → `None` hoặc 1, chọn `None`). Có thể thêm `metadata_extra["page_end"]`. Không có regex → luôn `None`. (Markdown convert từ PDF thường có marker kiểu `<!-- page 3 -->`.)

**Pitfall**
- `to_dict()` dùng `dataclasses.asdict` (deepcopy) nhưng export JSON phải `default=str`.
- Không để `prev_link/next_link` trỏ `short_id` ở chỗ này và `chunk_id` ở chỗ kia, chọn một (đã chọn `chunk_id`).
- Sau khi gán link, không được sắp xếp lại danh sách.

**Acceptance (invariants, viết thành test chung chạy trên nhiều fixture)**
1. `body[c.start_offset:c.end_offset] == c.text` cho mọi chunk.
2. Chunk sắp theo `start_offset` tăng dần, không chồng nhau.
3. `chunk_id` và `short_id` unique; `short_id` liên tục `chk_0001..chk_N`.
4. `chunks[i].next_link == chunks[i+1].chunk_id` và `chunks[i+1].prev_link == chunks[i].chunk_id`; chunk đầu `prev_link is None`, chunk cuối `next_link is None`.
5. Mọi placeholder đúng giá trị khởi tạo; hai chunk không share cùng list object.
6. `json.dumps([c.to_dict() ...], default=str)` không lỗi.
7. Chạy 2 lần cùng input → output y hệt (deterministic).
8. Mọi chunk `n_tokens <= max_length`; chunk `< min_length` chỉ được phép nếu có cờ `undersized`.

---

## 5. Pipeline (`MarkdownChunker`)

```python
class MarkdownChunker:
    def __init__(self, config: ChunkerConfig = ChunkerConfig(),
                 embedder: "SupportsEncode | None" = None): ...
    def chunk_text(self, text: str, *, document_id: str | None = None) -> list[Chunk]: ...
    def chunk_file(self, path: str | Path) -> list[Chunk]: ...
```

Thứ tự bước (không đảo):
1. `load_document` → `(metadata, body)`
2. `parse_sections` → `spans` (đã đếm token)
3. `merge_small_spans`
4. `split_oversized` cho từng span `> max_length`
5. Sắp lại theo `start`, kiểm tra không chồng
6. Gán `short_id`, `chunk_id`, link, page, metadata, placeholder
7. Trả về list

**Lý do thứ tự merge → split:** merge trước để gom mảnh vụn, split sau để xử lý phần dư; vì merge đã bị chặn `<= max_length` nên không tạo thêm chunk phải split lại.

**Pitfall:** Body rỗng / chỉ có frontmatter → trả `[]`, không crash. Tài liệu chỉ có 1 section nhỏ hơn `min_length` → 1 chunk có cờ `undersized`.

**Acceptance:** `example.py` chạy: đọc `tests/fixtures/sample.md`, in số chunk, in bảng `short_id | heading_path | n_tokens | start-end`, ghi `out.jsonl`.

---

## 6. Dependencies (`requirements.txt`)

```
python-frontmatter
tiktoken
numpy
sentence-transformers
# optional
llama-index-core   # chỉ cho test cross-check header path
chonkie            # tuỳ chọn, không dùng trong lõi
pytest
```

---

## 7. Code quality checklist

- Python 3.10+, type hints đầy đủ (`from __future__ import annotations`), docstring kiểu Google/NumPy cho mọi public class/hàm, nói rõ **đơn vị** (token vs char) ở tham số.
- Hàm nhỏ, thuần (pure) khi có thể: `parse_sections`, `merge_small_spans`, `split_oversized` nhận input → trả output, không side effect, dễ test.
- Dùng `logging` thay cho `print` (trừ `example.py`).
- Dependency injection cho embedder (interface có `encode(list[str]) -> np.ndarray`) để test bằng fake.
- Không magic number rải rác, mọi ngưỡng nằm trong `ChunkerConfig`.
- Chạy `ruff`/`mypy` nếu có, không để warning rõ ràng.

---

## 8. Fixture & test bắt buộc

`tests/fixtures/sample.md` cần có đủ các case sau (tiếng Việt, có dấu):
- Frontmatter có `doc_id`, `title`, `author`, một trường ngày tháng.
- Preamble trước heading đầu tiên.
- H1 → H2 → H3 bình thường; một chỗ nhảy cấp H1 → H3.
- Heading-only cha (tiêu đề ngay trước con).
- Hai nhánh H2 khác H1 cha, mỗi nhánh kết thúc bằng H3 rất ngắn (để test cấm cross-branch).
- Một section rất dài (~3000 tokens) gồm nhiều chủ đề rõ rệt (để test semantic split).
- Tiêu đề chứa ký tự `/`.
- Một section list bullet.

Test list: các Acceptance ở từng mục + invariants mục 4 + test lazy-load model + test với `ChunkerConfig` khác (vd min=30, max=300).

---

## 9. Definition of Done

- [ ] Tất cả Acceptance ở mục 1–5 pass
- [ ] `pytest` xanh (semantic test dùng fake embedder, không cần mạng)
- [ ] `example.py` chạy end-to-end, xuất `out.jsonl` hợp lệ
- [ ] `README.md` ngắn: cài đặt, cách đổi `min/max/embedding_model`, các quyết định thiết kế quan trọng (offset trên body sau frontmatter, uuid5 deterministic, luật merge, hạn chế setext heading)
- [ ] Không còn TODO / hàm rỗng
