# Tích hợp API mô hình lớn trong pipeline

## Bản đồ pipeline

```text
Markdown -> fallback metadata/frontmatter -> chunking -> embedding -> index
                                                          |
query -> query embedding -> retrieval -> context + prompt -> chat completion -> answer
```

Ba loại API có vai trò khác nhau:

| Bước | API thường dùng | Vai trò | Hỗ trợ hiện tại |
|---|---|---|---|
| Chunking | Tokenizer và embedding model | Giới hạn kích thước, nhận biết heading và điểm ngắt ngữ nghĩa | `md_chunker` dùng `tiktoken` và Sentence Transformers cục bộ |
| Embedding | Embeddings API | Biến query/chunk thành vector để tìm kiếm | Chọn local hoặc API tương thích OpenAI bằng cấu hình |
| Generate | Chat Completions API | Sinh câu trả lời từ query và các nguồn đã retrieve | Đã hỗ trợ API tương thích OpenAI |

Không nên gọi chat LLM cho từng câu chỉ để chia chunk: chi phí và độ trễ cao, kết quả khó tái lập. Nếu cần chunking theo ngữ nghĩa với model bên ngoài, nên dùng embedding API theo batch và viết adapter cho interface `encode()` của `SemanticSplitter`.

## Generate với API tương thích OpenAI

Đây là đường chạy trực tiếp của project. API client gửi `POST {RAG_LLM_BASE_URL}/chat/completions` với `model`, `messages`, `temperature` và `max_tokens`.

```bash
export RAG_LLM_BASE_URL=https://api.openai.com/v1
export RAG_LLM_MODEL=gpt-4o-mini
export RAG_LLM_API_KEY="$OPENAI_API_KEY"
uvicorn src.api.main:app --port 8000
```

Gọi qua RAG API:

```bash
curl -X POST http://localhost:8000/v1/rag/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"Chính sách hoàn tiền là gì?","generate":true}'
```

Gọi trực tiếp để kiểm tra credential/backend:

```bash
curl "$RAG_LLM_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $RAG_LLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Trả lời ngắn gọn: RAG là gì?"}],"temperature":0.1,"max_tokens":200}'
```

Các backend tương thích OpenAI thường dùng cùng cấu hình:

- Ollama: `RAG_LLM_BASE_URL=http://localhost:11434/v1`, API key có thể bỏ trống.
- vLLM: `RAG_LLM_BASE_URL=http://localhost:8000/v1`, model phải trùng tên model server expose.
- LM Studio: thường là `http://localhost:1234/v1`.

Nếu backend không cấu hình hoặc model không có, query vẫn chạy retrieval-only. `RAG_LLM_TIMEOUT_S`, `RAG_LLM_TEMPERATURE` và `RAG_LLM_MAX_OUTPUT_TOKENS` điều khiển request.

## Embedding API bên ngoài

Embedding API cần trả một vector cố định chiều cho mỗi input. Khi thay model, phải rebuild toàn bộ index; không trộn vector từ hai model hoặc hai chiều khác nhau.

Ví dụ OpenAI Embeddings API:

```bash
curl https://api.openai.com/v1/embeddings \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"text-embedding-3-small","input":["đoạn tài liệu 1","đoạn tài liệu 2"]}'
```

Trong code production, adapter nên:

1. Nhận `list[str]` và gửi theo batch giới hạn của provider.
2. Giữ đúng thứ tự vector theo input.
3. Chuẩn hóa vector L2 nếu index dùng tích vô hướng như baseline.
4. Có retry/backoff cho lỗi tạm thời và giới hạn concurrency.
5. Lưu tên model, dimension và cách chuẩn hóa vào manifest.
6. Dùng cùng một quy tắc cho passage và query; với E5 vẫn cần prefix `passage: ` và `query: `.

Project đã có provider `openai_compatible` cho API embeddings. Embedding mặc định vẫn là local Sentence Transformers. Provider API dùng endpoint `/embeddings`, tự batch theo `RAG_EMBEDDING_BATCH_SIZE`, kiểm tra dimension và chuẩn hóa vector.

```bash
# Local, mặc định
export RAG_EMBEDDING_PROVIDER=local
export RAG_EMBEDDING_MODEL=intfloat/multilingual-e5-small

# OpenAI hoặc server tương thích OpenAI
export RAG_EMBEDDING_PROVIDER=openai_compatible
export RAG_EMBEDDING_MODEL=text-embedding-3-small
export RAG_EMBEDDING_BASE_URL=https://api.openai.com/v1
export RAG_EMBEDDING_API_KEY="$OPENAI_API_KEY"

# Gemini Embeddings API
export RAG_EMBEDDING_PROVIDER=openai_compatible
export RAG_EMBEDDING_MODEL=gemini-embedding-2
export RAG_EMBEDDING_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export RAG_EMBEDDING_API_KEY="$GEMINI_API_KEY"
export RAG_QUERY_PREFIX=
export RAG_PASSAGE_PREFIX=
```

Ollama thường dùng `RAG_EMBEDDING_BASE_URL=http://localhost:11434/v1`; vLLM hoặc LM Studio dùng base URL mà server expose. Sau khi đổi provider hoặc model, phải rebuild toàn bộ index. Nếu dùng model không phải E5, nên đặt `RAG_QUERY_PREFIX=` và `RAG_PASSAGE_PREFIX=` để không thêm prefix `query: ` và `passage: `.

## Chunking có trợ giúp từ model

Chunker hiện dùng heading, token count và semantic splitter. Semantic splitter gọi `encode()` trên các cửa sổ câu để tìm điểm ngắt. Adapter embedding có thể được truyền vào `MarkdownChunker(config, embedder=...)`; object đó cần method:

```python
import numpy as np

class RemoteChunkEmbedder:
    def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
        # Gọi embeddings API theo batch, giữ nguyên thứ tự input.
        ...
```

Giữ `min_length` và `max_length` làm giới hạn cứng dù dùng model nào. Không đưa API key vào tài liệu hoặc source; dùng biến môi trường/secret manager. Với corpus lớn, nên chunk và embed offline bằng job hàng đợi thay vì thực hiện đồng bộ trong request upload.

## OpenAI và Gemini

OpenAI Chat Completions và Gemini đều dùng được trực tiếp với client hiện tại qua endpoint tương thích OpenAI. Gemini dùng base URL `https://generativelanguage.googleapis.com/v1beta/openai` và API key Gemini trong header Bearer:

```bash
export RAG_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export RAG_LLM_MODEL=gemini-3.8-flash
export RAG_LLM_API_KEY="$GEMINI_API_KEY"
```

Gemini embeddings cũng dùng được qua cùng base URL với model `gemini-embedding-2` hoặc `gemini-embedding-001`. Chat model và embedding model vẫn là hai cấu hình độc lập. Anthropic native API vẫn cần adapter riêng vì không dùng schema OpenAI-compatible này.

## Vận hành và chi phí

- Phát triển: dùng Ollama hoặc model local, `generate=false` để kiểm tra retrieval trước.
- Staging: dùng model embedding cố định, ghi log latency/token và bật timeout.
- Production: quản lý API key ngoài `.env`, giới hạn kích thước upload, retry có backoff và cache embedding theo hash nội dung.
- Upload hiện rebuild toàn bộ index; với corpus lớn nên chuyển sang incremental index hoặc worker background trước khi mở nhiều worker API.
