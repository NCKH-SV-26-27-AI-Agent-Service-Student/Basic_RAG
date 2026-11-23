1. Hybrid search
- Dùng query tìm các vector similar trong csdl bằng cosine, kết hợp bm25 tìm từ chính xác
2. Bảng trong input
- Cần parse thành câu văn bình thường, sau đó chunking đối với bảng cung cấp thông tin hoặc so sánh.
- Bảng có số liệu cần lưu thành parquet riêng, dùng llm với tool calling để truy xuất.
3. RAG có 7 loại câu hỏi, mỗi loại có cách giải quyết khác nhau
4. Chunking strategy:
- Theo header trước, sau đó chia nhỏ theo đoạn và ngữ nghĩa.
5. Một số câu hỏi có thể lọc theo metadata từ bước trước khi reranking.
6. Query gộp thì viết lại với các query nhỏ hơn để query