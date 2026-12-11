# Hướng dẫn thiết lập môi trường theo từng loại thiết bị

Tài liệu này hướng dẫn thiết lập môi trường cho **Basic_RAG** trên nhiều loại phần cứng và backend khác nhau: **macOS (Apple Silicon / Intel)**, **NVIDIA GPU (CUDA)**, **CPU thuần**, **CPU có NPU (AI PC)**, và **Cloud API (LLM API, NVIDIA NIM, Gemini, OpenAI, v.v.)**.

---

## Mục lục

- [1. Tổng quan kiến trúc & chọn cấu hình nhanh](#1-tổng-quan-kiến-trúc--chọn-cấu-hình-nhanh)
- [2. Bước chuẩn bị chung (Python & biến môi trường)](#2-bước-chuẩn-bị-chung-python--biến-môi-trường)
- [3. macOS (Apple Silicon M-series & Intel)](#3-macos-apple-silicon-m-series--intel)
- [4. NVIDIA GPU (CUDA trên Linux / Windows WSL2 / Colab / Docker)](#4-nvidia-gpu-cuda-trên-linux--windows-wsl2--colab--docker)
- [5. CPU thuần (Server / PC không GPU)](#5-cpu-thuần-server--pc-không-gpu)
- [6. CPU có NPU (Intel Core Ultra, AMD Ryzen AI, Qualcomm Snapdragon X)](#6-cpu-có-npu-intel-core-ultra-amd-ryzen-ai-qualcomm-snapdragon-x)
- [7. Cloud API & NVIDIA NIM (LLM API / Embedding API)](#7-cloud-api--nvidia-nim-llm-api--embedding-api)
- [8. Kiểm tra & xác minh sau khi thiết lập](#8-kiểm-tra--xác-minh-sau-khi-thiết-lập)

---

## 1. Tổng quan kiến trúc & chọn cấu hình nhanh

Pipeline mặc định của project gồm 3 thành phần có thể chạy **tách biệt hoặc kết hợp** giữa local và API:

1. **Chunking + Retrieval Embedding**:
   - Local mặc định qua `sentence-transformers` (PyTorch): `paraphrase-multilingual-MiniLM-L12-v2` (chunking) và `intfloat/multilingual-e5-small` (retrieval). Điều khiển device bằng `RAG_EMBEDDING_DEVICE`.
   - Hoặc chuyển sang **Embedding API** qua `RAG_EMBEDDING_PROVIDER=openai_compatible`.
2. **Reranker** (`BAAI/bge-reranker-v2-m3`):
   - Chạy qua `CrossEncoder` (`sentence-transformers` / PyTorch). Điều khiển device bằng `RAG_RERANKER_DEVICE`, hoặc tắt bằng `RAG_RERANKER_ENABLED=false`.
3. **LLM Generation**:
   - Gọi bất kỳ server/cloud nào hỗ trợ **OpenAI-compatible `/chat/completions`** thông qua `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL`, `RAG_LLM_API_KEY`. Nếu bỏ trống, API vẫn chạy ở chế độ `retrieval_only`.

### Bảng chọn nhanh

| Môi trường | `RAG_EMBEDDING_DEVICE` | `RAG_RERANKER_DEVICE` | LLM khuyến nghị | Ghi chú quan trọng |
|---|---|---|---|---|
| **Mac Apple Silicon (M1–M4)** | `mps` (hoặc trống) | `mps` (hoặc `cpu` nếu thiếu RAM) | Ollama / LM Studio / `mlx-lm` | Bật `PYTORCH_ENABLE_MPS_FALLBACK=1` nếu gặp op chưa hỗ trợ MPS |
| **Mac Intel** | `cpu` | `cpu` (hoặc tắt reranker) | Cloud API hoặc Ollama bản nhỏ | Không có MPS/CUDA |
| **NVIDIA GPU (CUDA)** | `cuda` | `cuda` | Ollama / vLLM / LM Studio | Cài đúng bản PyTorch có CUDA trước/sau `requirements.txt` |
| **CPU thuần** | `cpu` | `cpu` hoặc `RAG_RERANKER_ENABLED=false` | Cloud API hoặc Ollama Q4 (1B–3B) | Cài PyTorch CPU wheel để nhẹ đĩa; giới hạn `RAG_RERANK_MAX_CANDIDATES` |
| **CPU có NPU (AI PC)** | `cpu` hoặc Embedding API | `cpu` hoặc tắt | OpenVINO / Ryzen AI / QNN server expose `/v1` | Baseline dùng PyTorch (chưa gọi NPU trực tiếp cho `SentenceTransformer`) |
| **Cloud / NVIDIA NIM** | `openai_compatible` hoặc `cpu` local | `cpu` hoặc `false` (nếu server không có GPU) | NVIDIA NIM / Gemini / OpenAI / Groq / vLLM | Đổi embedding model bắt buộc **rebuild index** |

---

## 2. Bước chuẩn bị chung (Python & biến môi trường)

Project sử dụng **Python 3.11+** (xem [Dockerfile](../Dockerfile)).

### Tạo môi trường ảo (khuyến nghị `venv` hoặc `uv`)

```bash
# Kiểm tra phiên bản Python (nên dùng 3.11 hoặc 3.12)
python3 --version

# Tạo và kích hoạt virtualenv
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell/CMD

python -m pip install --upgrade pip
```

*(Tùy chọn với `uv` để cài nhanh hơn)*:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
```

### Tạo file cấu hình `.env`

```bash
cp .env.example .env
```

> **Lưu ý chung khi thay đổi Embedding:** Mỗi lần thay đổi `RAG_EMBEDDING_PROVIDER` hoặc `RAG_EMBEDDING_MODEL`, bạn **phải chạy lại lệnh ingest** để rebuild ChromaDB index trong `RAG_INDEX_DIR` (mặc định `data/index`). Nếu model mới không phải họ E5, hãy xóa giá trị `RAG_QUERY_PREFIX=` và `RAG_PASSAGE_PREFIX=`.

---

## 3. macOS (Apple Silicon M-series & Intel)

### 3.1. Apple Silicon (M1 / M2 / M3 / M4) — GPU Metal (`mps`)

PyTorch trên macOS ARM64 hỗ trợ tăng tốc phần cứng qua **MPS (Metal Performance Shaders)** với bộ nhớ hợp nhất (Unified Memory).

1. **Cài Xcode Command Line Tools (nếu chưa có):**

   ```bash
   xcode-select --install
   ```

2. **Cài đặt thư viện project:**

   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Kiểm tra PyTorch đã nhận MPS chưa:**

   ```bash
   python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
   ```

4. **Cấu hình `.env` cho Apple Silicon:**

   ```dotenv
   RAG_EMBEDDING_PROVIDER=local
   RAG_EMBEDDING_DEVICE=mps
   RAG_EMBEDDING_BATCH_SIZE=32

   RAG_RERANKER_ENABLED=true
   RAG_RERANKER_DEVICE=mps
   RAG_RERANK_BATCH_SIZE=16
   ```

   Khi chạy trên terminal, có thể đặt thêm biến fallback phòng trường hợp một toán tử PyTorch chưa có kernel MPS:

   ```bash
   export PYTORCH_ENABLE_MPS_FALLBACK=1
   ```

   > **Mẹo RAM trên Mac 8GB/16GB:** `BAAI/bge-reranker-v2-m3` chiếm khoảng 2–2.5 GB RAM. Nếu vừa chạy local LLM vừa chạy reranker bị tràn bộ nhớ (swap cao), hãy giảm `RAG_RERANK_BATCH_SIZE=4` hoặc `RAG_RERANK_MAX_CANDIDATES=10`, hoặc tắt reranker (`RAG_RERANKER_ENABLED=false`) / dùng Cloud LLM.

5. **Chạy Local LLM trên Apple Silicon:**
   - **Cách A — Ollama (đơn giản nhất, tự dùng Metal GPU):**
     ```bash
     brew install ollama
     ollama serve &
     ollama pull llama3.2
     ```
     Trong `.env`:
     ```dotenv
     RAG_LLM_BASE_URL=http://localhost:11434/v1
     RAG_LLM_MODEL=llama3.2
     RAG_LLM_API_KEY=
     ```
   - **Cách B — Apple MLX (`mlx-lm`, tối ưu sâu cho Apple Silicon Unified Memory):**
     ```bash
     pip install mlx-lm
     mlx_lm.server --model mlx-community/Llama-3.2-3B-Instruct-4bit --port 8080
     ```
     Trong `.env`:
     ```dotenv
     RAG_LLM_BASE_URL=http://localhost:8080/v1
     RAG_LLM_MODEL=mlx-community/Llama-3.2-3B-Instruct-4bit
     RAG_LLM_API_KEY=
     ```
   - **Cách C — LM Studio:** Chọn runtime MLX hoặc llama.cpp (Metal), bật **Local Server** ở cổng `1234` và trỏ `RAG_LLM_BASE_URL=http://localhost:1234/v1`.

### 3.2. Intel Mac (`x86_64`)

Intel Mac không hỗ trợ CUDA hoặc MPS:

- Đặt `RAG_EMBEDDING_DEVICE=cpu` và `RAG_RERANKER_DEVICE=cpu`.
- Nên đặt `RAG_RERANKER_ENABLED=false` (hoặc `RAG_RERANK_MAX_CANDIDATES=8`) để tránh chậm khi query.
- Nên dùng **Cloud LLM API** (xem [Mục 7](#7-cloud-api--nvidia-nim-llm-api--embedding-api)) thay vì chạy LLM local.

---

## 4. NVIDIA GPU (CUDA trên Linux / Windows WSL2 / Colab / Docker)

### 4.1. Yêu cầu hệ thống & kiểm tra Driver

Đảm bảo đã cài NVIDIA Driver (trên Windows nên chạy trong **WSL2 Ubuntu** hoặc cài CUDA driver cho Windows; trên Linux cài driver hỗ trợ CUDA 12.x):

```bash
nvidia-smi
```

Lệnh này phải hiển thị tên GPU, dung lượng VRAM và phiên bản CUDA Driver (ví dụ `CUDA Version: 12.4`).

### 4.2. Cài PyTorch bản CUDA + thư viện project

Trên Windows (và một số hệ thống Linux), `pip install -r requirements.txt` có thể kéo bản PyTorch CPU-only. Hãy **cài tường minh PyTorch CUDA trước**, sau đó mới cài `requirements.txt`:

```bash
# Ví dụ với CUDA 12.4 (hoặc thay cu124 bằng cu121 / cu118 tùy driver)
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Kiểm tra PyTorch nhận GPU CUDA:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

### 4.3. Cấu hình `.env` cho CUDA

```dotenv
RAG_EMBEDDING_PROVIDER=local
RAG_EMBEDDING_DEVICE=cuda
RAG_EMBEDDING_BATCH_SIZE=64

RAG_RERANKER_ENABLED=true
RAG_RERANKER_DEVICE=cuda
RAG_RERANK_BATCH_SIZE=32
```

- **Nếu dùng nhiều GPU**: có thể tách device, ví dụ `RAG_EMBEDDING_DEVICE=cuda:0` và `RAG_RERANKER_DEVICE=cuda:1`.
- **Nếu GPU VRAM nhỏ (4GB–8GB) và chạy chung với Local LLM**:
  - Giữ `RAG_EMBEDDING_DEVICE=cpu` (model `multilingual-e5-small` rất nhẹ, chạy CPU nhanh) để dành toàn bộ VRAM cho LLM + Reranker, hoặc giảm `RAG_RERANK_BATCH_SIZE=8`, `RAG_RERANK_MAX_LENGTH=512`.

### 4.4. Local LLM trên CUDA (Ollama / vLLM)

- **Ollama:**
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ollama pull qwen2.5:7b
  ```
  `.env`: `RAG_LLM_BASE_URL=http://localhost:11434/v1`, `RAG_LLM_MODEL=qwen2.5:7b`.

- **vLLM (throughput cao cho server NVIDIA GPU):**
  *(Lưu ý: vLLM mặc định chạy cổng `8000`, hãy chạy vLLM ở cổng `8001` hoặc đổi cổng của `uvicorn` sang `8080` để không đụng port)*
  ```bash
  pip install vllm
  vllm serve Qwen/Qwen2.5-7B-Instruct --port 8001 --gpu-memory-utilization 0.75
  ```
  `.env`:
  ```dotenv
  RAG_LLM_BASE_URL=http://localhost:8001/v1
  RAG_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
  RAG_LLM_API_KEY=
  ```

### 4.5. Docker với NVIDIA GPU

Cài `nvidia-container-toolkit` trên host, sau đó chạy container kèm `--gpus all`:

```bash
docker build -t basic-rag .
docker run --rm --gpus all -p 8000:8000 \
  --env-file .env \
  -v "$PWD/data/index:/app/data/index" \
  basic-rag
```

> **Mẹo nhẹ image Docker:** [Dockerfile](../Dockerfile) mặc định cài `requirements.txt` trực tiếp. Nếu triển khai production trên Linux CUDA, có thể pre-install `torch` CUDA wheel hoặc CPU wheel trong Dockerfile tùy máy chủ có GPU hay không.

### 4.6. Google Colab (T4 GPU)

Project đã có sẵn notebook [colab_t4_rag.ipynb](../colab_t4_rag.ipynb) thiết lập toàn bộ pipeline trên GPU T4.

---

## 5. CPU thuần (Server / PC không GPU)

Phù hợp cho máy chủ chỉ có CPU, VM cloud giá rẻ, hoặc chạy API hoàn toàn với LLM bên ngoài.

### 5.1. Cài PyTorch bản CPU-only (tiết kiệm ~2–4 GB ổ đĩa)

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Kiểm tra:

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
```

### 5.2. Cấu hình `.env` & tối ưu hiệu năng CPU

```dotenv
RAG_EMBEDDING_PROVIDER=local
RAG_EMBEDDING_DEVICE=cpu
RAG_EMBEDDING_BATCH_SIZE=16

# Tùy chọn 1: Tắt reranker để phản hồi nhanh (< 200ms cho retrieval)
RAG_RERANKER_ENABLED=false

# Tùy chọn 2: Nếu vẫn bật reranker trên CPU, hãy giới hạn số candidate cần rerank
# RAG_RERANKER_ENABLED=true
# RAG_RERANKER_DEVICE=cpu
# RAG_RERANK_BATCH_SIZE=8
# RAG_RERANK_MAX_CANDIDATES=10
# RAG_DENSE_CANDIDATES=15
# RAG_BM25_CANDIDATES=15
```

Thiết lập số luồng CPU bằng số **physical cores** (tránh oversubscription làm chậm hơn):

```bash
# Ví dụ máy có 8 physical cores
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
```

### 5.3. Lựa chọn LLM khi máy chỉ có CPU

- **Khuyến nghị 1 (Tốt nhất):** Dùng Cloud LLM API (OpenAI / Gemini / NVIDIA NIM / Groq — xem [Mục 7](#7-cloud-api--nvidia-nim-llm-api--embedding-api)). Nếu muốn nhẹ tối đa cho cả bước embedding, đổi luôn `RAG_EMBEDDING_PROVIDER=openai_compatible`.
- **Khuyến nghị 2 (Offline hoàn toàn):** Dùng Ollama / `llama.cpp` với model quantized nhỏ (`llama3.2:1b`, `llama3.2:3b`, `qwen2.5:3b`):
  ```bash
  ollama pull qwen2.5:3b
  ```

---

## 6. CPU có NPU (Intel Core Ultra, AMD Ryzen AI, Qualcomm Snapdragon X)

### 6.1. Hiện trạng hỗ trợ trong code baseline

Trong code hiện tại (`src/rag_app/embedder.py` và `src/rag_app/retriever.py`), `SentenceTransformer` và `CrossEncoder` gọi PyTorch trực tiếp bằng tham số `device` (`cpu`, `cuda`, `mps`). **PyTorch chuẩn hiện chưa chạy trực tiếp `SentenceTransformer` trên NPU** chỉ bằng cách gán `RAG_EMBEDDING_DEVICE=npu`.

Vì vậy, trên các dòng **AI PC có NPU**, cách triển khai sạch nhất và không phải viết lại pipeline là:

1. **Dùng NPU cho LLM (và tùy chọn Embedding) thông qua một local inference server chuẩn OpenAI API** (`http://localhost:<port>/v1`).
2. **Trỏ `Basic_RAG` vào server đó** qua `RAG_LLM_BASE_URL` và `RAG_EMBEDDING_PROVIDER=openai_compatible`.

Dưới đây là hướng dẫn theo từng hãng NPU.

---

### 6.2. Intel Core Ultra (Meteor Lake / Lunar Lake / Arrow Lake — Intel AI Boost NPU)

Intel hỗ trợ NPU thông qua **OpenVINO** (OpenVINO GenAI / OpenVINO Model Server - OVMS).

1. **Cài driver NPU:**
   - **Windows**: Cài *Intel NPU Driver* mới nhất từ Intel.
   - **Linux (Ubuntu 22.04/24.04)**: Cài gói `intel-driver-compiler-npu`, `intel-fw-npu`, `intel-level-zero-npu` theo hướng dẫn `linux-npu-driver` của Intel.

2. **Chạy LLM trên NPU qua OpenVINO Model Server (OVMS) expose OpenAI API:**
   - Export hoặc tải model IR OpenVINO (ví dụ INT4 quantized) và chạy OVMS với `target_device: "NPU"` (hoặc `AUTO:NPU,GPU,CPU`) tại cổng `8000` (hoặc `8080` nếu API RAG chạy cổng `8000`).
   - Hoặc dùng các app hỗ trợ OpenVINO NPU trên Windows (như Intel AI Playground / Ollama-OpenVINO / IPEX-LLM portable) bật OpenAI-compatible server.

3. **Cấu hình `.env` trong `Basic_RAG`:**
   ```dotenv
   # Phần retrieval embedding & chunking chạy CPU (hoặc gọi endpoint OpenVINO Embedding nếu có)
   RAG_EMBEDDING_PROVIDER=local
   RAG_EMBEDDING_DEVICE=cpu
   RAG_RERANKER_ENABLED=false

   # Trỏ LLM về local server đang chạy trên Intel NPU
   RAG_LLM_BASE_URL=http://localhost:8080/v1
   RAG_LLM_MODEL=OpenVINO/Qwen2.5-3B-Instruct-int4-ov
   RAG_LLM_API_KEY=
   ```

*(Nâng cao)* Nếu muốn chạy luôn **Embedding trên NPU/iGPU bằng OpenVINO** trong Python thay vì CPU, bạn có thể cài `optimum[openvino]` và truyền `backend="openvino"` khi khởi tạo `SentenceTransformer` (`sentence-transformers >= 3.x`), đồng thời đặt `model_kwargs={"device": "NPU"}` hoặc `"GPU"` trong `src/rag_app/embedder.py`.

---

### 6.3. AMD Ryzen AI (XDNA / XDNA 2 NPU)

AMD hỗ trợ NPU trên Windows (và từng phần trên Linux) qua **Ryzen AI Software** (ONNX Runtime VitisAI Execution Provider) và **Lemonade Server** (server OpenAI-compatible chính thức từ AMD hỗ trợ cả NPU, iGPU và Hybrid).

1. **Cài đặt:**
   - Cài **AMD NPU Driver** (IPU/NPU driver trên Windows) và **Lemonade Server** / **Ryzen AI SDK**.
   - Kiểm tra NPU hoạt động trong Device Manager (Windows) hoặc `xrt-smi` (Linux).

2. **Chạy model LLM trên NPU/Hybrid qua Lemonade Server:**
   ```bash
   lemonade-server serve --port 8080
   ```
   Tải model tối ưu cho Ryzen AI (ONNX/OGA format dành cho NPU hoặc Hybrid NPU+iGPU).

3. **Cấu hình `.env` trong `Basic_RAG`:**
   ```dotenv
   RAG_EMBEDDING_PROVIDER=local
   RAG_EMBEDDING_DEVICE=cpu
   RAG_RERANKER_ENABLED=false

   RAG_LLM_BASE_URL=http://localhost:8080/api/v1
   # Hoặc http://localhost:8080/v1 tùy phiên bản Lemonade Server
   RAG_LLM_MODEL=Qwen2.5-3B-Instruct-Hybrid
   RAG_LLM_API_KEY=
   ```

---

### 6.4. Qualcomm Snapdragon X (Windows on ARM — Hexagon NPU)

Trên máy Windows on ARM (Snapdragon X Elite / Plus):

1. **Lưu ý cài Python & Wheel ARM64:**
   - Dùng **Python ARM64 native** (tránh bản x64 giả lập vì rất chậm và không gọi được NPU).
   - Một số package như `chromadb` hoặc `numpy` cần trình biên dịch MSVC ARM64 nếu không có sẵn wheel cho bản Python quá mới — khuyến nghị dùng **Python 3.11 ARM64** hoặc **3.12 ARM64**.

2. **Chạy LLM / Embedding trên Hexagon NPU:**
   - Cài **Microsoft Foundry Local** (tự động chọn **QNN Execution Provider** chạy trên Hexagon NPU) hoặc **Qualcomm AI Hub / ONNX Runtime QNN** (`onnxruntime-qnn`), hoặc **LM Studio bản Windows ARM64** có hỗ trợ NPU backend.
   - Bật Local OpenAI-compatible Server (ví dụ cổng `5272` hoặc `1234`).

3. **Cấu hình `.env`:**
   ```dotenv
   RAG_EMBEDDING_PROVIDER=local
   RAG_EMBEDDING_DEVICE=cpu
   RAG_RERANKER_ENABLED=false

   RAG_LLM_BASE_URL=http://localhost:5272/v1
   RAG_LLM_MODEL=<ten-model-qnn-tren-server>
   RAG_LLM_API_KEY=
   ```

---

### 6.5. Apple Neural Engine (ANE trên Apple Silicon)

Trên macOS Apple Silicon, **MPS** (GPU) và **MLX** thường dễ thiết lập và đạt băng thông cao hơn cho LLM/Embedding so với ANE. Nếu muốn tận dụng ANE cho model nhỏ (như embedding), cần convert model sang CoreML (`.mlpackage`) qua `coremltools` và bọc adapter `encode()` riêng; đối với `Basic_RAG`, khuyến nghị dùng `mps` (xem [Mục 3](#3-macos-apple-silicon-m-series--intel)).

---

## 7. Cloud API & NVIDIA NIM (LLM API / Embedding API)

`Basic_RAG` kết nối với các dịch vụ Cloud thông qua giao thức **OpenAI-compatible REST API** trong:
- `src/rag_app/llm.py` (`OpenAICompatClient` gọi `POST {RAG_LLM_BASE_URL}/chat/completions`)
- `src/rag_app/embedder.py` (`OpenAICompatibleEmbedder` gọi `POST {RAG_EMBEDDING_BASE_URL}/embeddings`)

Khi dùng Cloud API hoàn toàn (cả Embedding lẫn LLM), máy chạy `Basic_RAG` **không cần GPU** — chỉ cần cài PyTorch CPU-only (hoặc Docker image chuẩn) để chạy chunking/API server nhẹ nhàng.

> **Lưu ý khi dùng Embedding API ngoài:**
> 1. Bắt buộc đặt `RAG_QUERY_PREFIX=` và `RAG_PASSAGE_PREFIX=` rỗng (trừ khi bạn dùng đúng dòng model E5).
> 2. Với bước **chunking**, `MarkdownChunker` sẽ tự dùng `OpenAICompatibleEmbedder` làm semantic splitter khi `RAG_EMBEDDING_PROVIDER=openai_compatible` (xem `src/rag_app/ingest.py`).
> 3. Nếu server không có GPU, nên đặt `RAG_RERANKER_ENABLED=false` hoặc `RAG_RERANK_MAX_CANDIDATES=10` trên CPU.

---

### 7.1. NVIDIA API Catalog / NVIDIA NIM (`build.nvidia.com`)

NVIDIA cung cấp cloud API miễn phí thử nghiệm / trả phí theo chuẩn OpenAI tại `https://integrate.api.nvidia.com/v1`, và cho phép self-host container **NVIDIA NIM** nội bộ với cùng cấu trúc API.

1. **Lấy API Key:** Đăng nhập [build.nvidia.com](https://build.nvidia.com), chọn model và bấm **Get API Key** (key có dạng `nvapi-...`).

2. **Cấu hình LLM qua NVIDIA API trong `.env`:**
   ```dotenv
   RAG_LLM_BASE_URL=https://integrate.api.nvidia.com/v1
   RAG_LLM_MODEL=meta/llama-3.3-70b-instruct
   RAG_LLM_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxx
   RAG_LLM_TIMEOUT_S=60
   RAG_LLM_TEMPERATURE=0.1
   RAG_LLM_MAX_OUTPUT_TOKENS=700
   ```
   *(Một số model phổ biến khác trên NVIDIA API Catalog: `meta/llama-3.1-8b-instruct`, `nvidia/llama-3.1-nemotron-70b-instruct`, `qwen/qwen2.5-72b-instruct` — kiểm tra tên model chính xác trên catalog trước khi chạy).*

3. **Nếu chạy NVIDIA NIM self-hosted (on-prem GPU):**
   Chỉ cần đổi `RAG_LLM_BASE_URL` sang địa chỉ container NIM của bạn:
   ```dotenv
   RAG_LLM_BASE_URL=http://<nim-server-ip>:8000/v1
   RAG_LLM_MODEL=meta/llama-3.1-8b-instruct
   RAG_LLM_API_KEY=
   ```

4. **Lưu ý về NVIDIA NIM Embedding API:**
   - Một số endpoint embedding của NVIDIA NIM (ví dụ `nvidia/nv-embedqa-e5-v5` hoặc `nvidia/llama-3.2-nv-embedqa-1b-v2`) yêu cầu thêm tham số `"input_type": "query"` hoặc `"passage"` trong JSON body (mặc định `OpenAICompatibleEmbedder` trong `src/rag_app/embedder.py` chỉ gửi `{"model": ..., "input": ...}`).
   - Vì vậy với NVIDIA NIM:
     - **Cách dễ nhất**: Dùng `RAG_EMBEDDING_PROVIDER=local` (`intfloat/multilingual-e5-small` hoặc dùng Embedding API của OpenAI/Gemini), và chỉ dùng NVIDIA NIM cho `RAG_LLM_*`.
     - **Hoặc** test endpoint `/embeddings` của model NIM bằng `curl` trước; nếu model chấp nhận payload chuẩn OpenAI không cần `input_type` (hoặc dùng qua proxy như LiteLLM tự thêm `input_type`), cấu hình:
       ```dotenv
       RAG_EMBEDDING_PROVIDER=openai_compatible
       RAG_EMBEDDING_BASE_URL=https://integrate.api.nvidia.com/v1
       RAG_EMBEDDING_MODEL=baai/bge-m3
       RAG_EMBEDDING_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxx
       RAG_QUERY_PREFIX=
       RAG_PASSAGE_PREFIX=
       ```

---

### 7.2. Google Gemini (qua OpenAI-compatible Endpoint)

Google AI Studio hỗ trợ trực tiếp endpoint tương thích OpenAI cho cả Chat và Embeddings:

```dotenv
# Embedding via Gemini API
RAG_EMBEDDING_PROVIDER=openai_compatible
RAG_EMBEDDING_MODEL=gemini-embedding-001
RAG_EMBEDDING_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
RAG_EMBEDDING_API_KEY=AIzaSyxxxxxxxxxxxxxxxxxxxx
RAG_QUERY_PREFIX=
RAG_PASSAGE_PREFIX=

# Generation via Gemini API
RAG_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
RAG_LLM_MODEL=gemini-2.5-flash
RAG_LLM_API_KEY=AIzaSyxxxxxxxxxxxxxxxxxxxx
```

*(Bạn cũng có thể thay `gemini-embedding-001` bằng `gemini-embedding-2` hoặc `gemini-2.5-flash` bằng model Gemini mới hơn có trên AI Studio).*

---

### 7.3. OpenAI

```dotenv
# Embedding via OpenAI
RAG_EMBEDDING_PROVIDER=openai_compatible
RAG_EMBEDDING_MODEL=text-embedding-3-small
RAG_EMBEDDING_BASE_URL=https://api.openai.com/v1
RAG_EMBEDDING_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx
RAG_QUERY_PREFIX=
RAG_PASSAGE_PREFIX=

# Generation via OpenAI
RAG_LLM_BASE_URL=https://api.openai.com/v1
RAG_LLM_MODEL=gpt-4o-mini
RAG_LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx
```

---

### 7.4. Các Cloud Provider tương thích OpenAI khác

Chỉ cần thay `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL`, `RAG_LLM_API_KEY` theo bảng sau:

| Provider | `RAG_LLM_BASE_URL` | Ví dụ `RAG_LLM_MODEL` | Ghi chú |
|---|---|---|---|
| **Groq** | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` | Tốc độ inference rất cao |
| **Together AI** | `https://api.together.xyz/v1` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | Hỗ trợ cả `/embeddings` (ví dụ `BAAI/bge-large-en-v1.5`) |
| **OpenRouter** | `https://openrouter.ai/api/v1` | `google/gemini-2.5-flash` hoặc `anthropic/claude-3.5-sonnet` | Truy cập nhiều hãng qua 1 API key |
| **Fireworks AI** | `https://api.fireworks.ai/inference/v1` | `accounts/fireworks/models/llama-v3p3-70b-instruct` | Hỗ trợ OpenAI-compatible chat & embeddings |
| **DeepSeek** | `https://api.deepseek.com/v1` | `deepseek-chat` | Chỉ dùng cho LLM generation |
| **vLLM / TGI / SGLang (Cloud VM)** | `http://<vm-ip>:<port>/v1` | Tên model trên server | Tự host trên GPU cloud |

---

### 7.5. Dùng Anthropic Claude / AWS Bedrock / Vertex AI (không hỗ trợ OpenAI schema gốc)

`OpenAICompatClient` chưa hỗ trợ native schema của Anthropic (`/v1/messages`). Nếu muốn dùng Claude hoặc AWS Bedrock mà **không sửa code project**, hãy chạy **LiteLLM Proxy** làm cầu nối OpenAI-compatible:

```bash
pip install 'litellm[proxy]'
export ANTHROPIC_API_KEY="sk-ant-..."
litellm --model claude-3-5-sonnet-latest --port 4000
```

Sau đó cấu hình `.env`:

```dotenv
RAG_LLM_BASE_URL=http://localhost:4000/v1
RAG_LLM_MODEL=claude-3-5-sonnet-latest
RAG_LLM_API_KEY=anything
```

*(Hoặc gọi Claude gián tiếp qua **OpenRouter** như mục 7.4).*

---

## 8. Kiểm tra & xác minh sau khi thiết lập

Sau khi cấu hình xong `.env`, thực hiện lần lượt các bước sau từ thư mục gốc project:

### Bước 1: Kiểm tra kết nối LLM / Embedding API (nếu dùng Cloud hoặc Local server)

```bash
# Kiểm tra Chat Completions endpoint
curl "$RAG_LLM_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $RAG_LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$RAG_LLM_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Xin chào\"}],\"max_tokens\":50}"
```

Nếu dùng `RAG_EMBEDDING_PROVIDER=openai_compatible`:

```bash
curl "$RAG_EMBEDDING_BASE_URL/embeddings" \
  -H "Authorization: Bearer $RAG_EMBEDDING_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$RAG_EMBEDDING_MODEL\",\"input\":[\"kiểm tra embedding\"]}"
```

### Bước 2: Ingest tài liệu và tạo index

```bash
python -m src.rag_app.ingest --input ./resource_docs --index-dir data/index
```

### Bước 3: Khởi động FastAPI server (1 worker)

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

### Bước 4: Kiểm tra `/healthz` và truy vấn thử

```bash
curl http://localhost:8000/healthz
```

Kết quả mong đợi có `"status": "ok"`, `"index_loaded": true`, và `"llm_configured": true` (nếu đã cấu hình LLM).

Gọi thử query RAG:

```bash
curl -X POST http://localhost:8000/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Tóm tắt nội dung chính trong tài liệu","generate":true}'
```

### Bước 5: Chạy unit test (tùy chọn)

```bash
pytest
```
