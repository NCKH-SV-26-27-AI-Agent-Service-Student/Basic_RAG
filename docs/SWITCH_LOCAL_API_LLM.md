# Chuyển đổi giữa Local LLM và API LLM

Project dùng endpoint Chat Completions tương thích OpenAI. Chỉ cần đổi các biến `RAG_LLM_*` rồi khởi động lại API.

## Local LLM với Ollama

```bash
ollama run llama3.2

export RAG_LLM_BASE_URL=http://localhost:11434/v1
export RAG_LLM_MODEL=llama3.2
unset RAG_LLM_API_KEY

uvicorn src.api.main:app --port 8000
```

## API LLM

Ví dụ OpenAI:

```bash
export RAG_LLM_BASE_URL=https://api.openai.com/v1
export RAG_LLM_MODEL=gpt-4o-mini
export RAG_LLM_API_KEY="$OPENAI_API_KEY"

uvicorn src.api.main:app --port 8000
```

Các server tương thích OpenAI khác như vLLM hoặc LM Studio chỉ cần thay `RAG_LLM_BASE_URL` và `RAG_LLM_MODEL` theo server.

## Kiểm tra

```bash
curl -X POST http://localhost:8000/v1/rag/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"RAG là gì?","generate":true}'
```

Nếu chưa cấu hình `RAG_LLM_BASE_URL` và `RAG_LLM_MODEL`, API vẫn truy xuất tài liệu nhưng trả `retrieval_only`. Các biến `RAG_LLM_TIMEOUT_S`, `RAG_LLM_TEMPERATURE` và `RAG_LLM_MAX_OUTPUT_TOKENS` điều chỉnh request.

## Lưu ý embedding

Đổi LLM generate không làm thay đổi embedding. Chỉ đổi `RAG_EMBEDDING_PROVIDER` hoặc `RAG_EMBEDDING_MODEL` khi muốn chuyển embedding local/API; khi đó cần rebuild index. Xem thêm [LLM_APIS.md](LLM_APIS.md).
