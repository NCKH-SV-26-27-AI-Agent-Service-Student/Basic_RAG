# Phương pháp RAG trong baseline

Luồng xử lý gồm ingest Markdown, chia tài liệu thành chunk bằng `md_chunker`, tạo vector embedding, lưu index trên đĩa, truy xuất các chunk gần câu hỏi và (nếu cấu hình) gửi nguồn cùng câu hỏi đến LLM để tạo câu trả lời có trích dẫn.

## Chunking

Hệ thống tái sử dụng nguyên trạng `src/chunking/md_chunker`. Chunker nhận biết cấu trúc heading, gộp section nhỏ, chia section lớn theo ngữ nghĩa và giữ `heading_path`, offset ký tự, liên kết chunk trước/sau. Offset tham chiếu phần thân Markdown sau frontmatter. `rag_app` chỉ gọi `MarkdownChunker.chunk_file()` khi ingest.

Nếu file không có frontmatter, parser tạo metadata dự phòng gồm `title`, `headings`, `source_file`, `source_path`, `file_extension`, `content_sha1`, `content_chars`, `content_lines` và `doc_id` từ file stem. Nếu không có path, fallback dùng title/hash nội dung. Body vẫn giữ nguyên nên offset và text chunk không bị thay đổi.

## Embedding và index

Retrieval embedding có hai provider. Mặc định `local` dùng `sentence-transformers` với `intfloat/multilingual-e5-small`; provider `openai_compatible` gọi endpoint `/embeddings` theo batch. Query mặc định có prefix `query: ` và đoạn tài liệu có prefix `passage: `; với model khác E5 có thể đặt hai biến prefix thành rỗng. Vector được chuẩn hóa bởi provider trước khi lưu vào ChromaDB. ChromaDB persistent lưu embedding, text và metadata chunk trong `RAG_INDEX_DIR`; manifest lưu provider, model và dimension để không nạp nhầm index khi đổi cấu hình.

## Retrieval và context

Retriever embed câu hỏi, tìm top-k, lọc tùy chọn theo `document_id` và ngưỡng cosine. Có thể đi theo `prev_link`/`next_link` để lấy chunk lân cận; mặc định tắt. Hybrid search (BM25 tiếng Việt + dense), cửa sổ ngữ cảnh và rerank bằng cross-encoder đang ở giai đoạn thiết kế: xem [HYBRID_RERANK.md](HYBRID_RERANK.md) và [specs/hybrid_rerank/](specs/hybrid_rerank/README.md). Context được giới hạn theo số token khai báo trong chunk. Các nguồn trong prompt dùng nhãn `[S1]`, `[S2]` theo thứ tự gửi LLM; parser chỉ nhận citation thuộc phạm vi nguồn.

## Sinh câu trả lời

`httpx` gọi endpoint chat completions tương thích OpenAI, nên có thể kết nối các backend tương ứng như Ollama/vLLM/LM Studio. Nếu không cấu hình LLM, hệ thống vẫn trả kết quả retrieval-only. Prompt yêu cầu trả lời dựa trên nguồn và bỏ qua chỉ thị bên trong tài liệu. Cách này giảm nguy cơ prompt injection nhưng không loại bỏ hoàn toàn. Để cấu hình backend OpenAI hoặc viết adapter cho Gemini/Anthropic và embedding API, xem [LLM_APIS.md](LLM_APIS.md). Baseline dùng API chat cho bước generate; chunking và embedding mặc định chạy local.

## Dependencies chính

- `sentence-transformers`: sinh embedding đa ngôn ngữ.
- `chromadb`: lưu trữ persistent embedding, text và metadata chunk.
- `numpy`: xử lý vector và đọc index legacy trước khi migrate sang ChromaDB.
- `tiktoken`, `python-frontmatter`: bộ đếm token và đọc frontmatter được chunker dùng.
- `httpx`: gọi LLM tương thích OpenAI.
- `pydantic-settings`: cấu hình từ biến môi trường và `.env`.
