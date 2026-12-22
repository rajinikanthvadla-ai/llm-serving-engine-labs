# 🟩 Lab 05: Serve the model with NVIDIA Triton Inference Server

**NVIDIA Triton** is the inference server used by many large companies to serve all kinds of models (LLMs, vision, speech, classic ML) from one server. Its central idea is the **model repository**: a folder with a fixed layout and a `config.pbtxt` per model. In this lab you build that repository for the Qwen model and serve it with Triton's **Python backend** on CPU.

| | |
|---|---|
| ⏱️ **Time** | 40 minutes. ⚠️ The image is about **9 GB**. Pull it before class: `./setup/scripts/03-prepull-images.sh --all` |
| ✅ **Before you start** | [setup](../../setup/) done. Previous lab cleaned up to free memory |
| 💻 **Runs on** | Mac, Windows (Git Bash), Linux. CPU only (Triton also runs without a GPU) |

## 🎯 What you will learn

- ✅ Triton's model repository layout and `config.pbtxt`
- ✅ Backends: how Triton runs PyTorch, ONNX, TensorRT, vLLM or plain Python code
- ✅ Writing a Python backend model (`initialize` and `execute`)
- ✅ The KServe v2 protocol: `/v2/models/<name>/infer` and `/generate`
- ✅ Triton's three ports: HTTP 8000, gRPC 8001, metrics 8002

## ⚡ Quick run (copy and paste)

From the repository root:
```bash
cd labs/05-triton
./scripts/01-deploy.sh    # ConfigMap + Deployment, wait until the model is READY
./scripts/02-test.sh      # repository index, config, generate, infer, metrics
./scripts/03-cleanup.sh   # remove it
```

---

## 🧠 What Triton is

| Idea | Meaning |
|---|---|
| 📁 **Model repository** | A folder (local, S3, GCS or Azure) with one subfolder per model and one numbered subfolder per version |
| 📝 **config.pbtxt** | Describes the model: name, backend, inputs, outputs, batching, how many copies (instances) |
| 🔌 **Backend** | The runtime that executes the model: `pytorch`, `onnxruntime`, `tensorrt`, `tensorrtllm`, `vllm`, `openvino`, `python`, ... |
| 🧾 **KServe v2 protocol** | Standard REST/gRPC API: `/v2/health/ready`, `/v2/models/<name>/infer`. The same API KServe uses |
| 🔀 **Many models, one server** | One Triton process can serve dozens of models of different types, each with its own versions |

### 📁 The model repository

![the model repository](images/01-the-model-repository.png)

The same layout serves other model types. Only the files inside the version folder change:

| Backend | Version folder contains |
|---|---|
| `python` (this lab) | `model.py` |
| `onnxruntime` | `model.onnx` |
| `pytorch` | `model.pt` (TorchScript) |
| `tensorrt` | `model.plan` (compiled engine) |
| `vllm` | `model.json` (vLLM engine arguments) |
| `tensorrtllm` | compiled TensorRT-LLM engine files |

### 🏗️ What we deploy

![what we deploy](images/02-what-we-deploy.png)

---

## 1️⃣ The model configuration

File: [`model_repository/qwen/config.pbtxt`](./model_repository/qwen/config.pbtxt)
```
name: "qwen"                 # must match the folder name
backend: "python"            # run 1/model.py
max_batch_size: 0            # no automatic batching by Triton

input [
  { name: "text_input"  data_type: TYPE_STRING  dims: [ 1 ] },
  { name: "max_tokens"  data_type: TYPE_INT32   dims: [ 1 ]  optional: true }
]
output [
  { name: "text_output" data_type: TYPE_STRING  dims: [ 1 ] }
]

instance_group [ { kind: KIND_CPU  count: 1 } ]     # KIND_GPU on a GPU node

parameters: { key: "model_path" value: { string_value: "/models/Qwen2.5-0.5B-Instruct" } }
```
- Triton is **typed**: every input and output has a name, a data type and a shape. Requests that do not match are rejected before your code runs.
- `instance_group.count` = how many copies of the model are loaded, to serve requests in parallel.
- `parameters` = custom values your code can read.

## 2️⃣ The Python backend code

File: [`model_repository/qwen/1/model.py`](./model_repository/qwen/1/model.py)

![2 the python backend code](images/03-2-the-python-backend-code.png)

- `initialize()` runs **once** when Triton loads the model: it reads `model_path` from `config.pbtxt` and loads the tokenizer and weights with Hugging Face Transformers.
- `execute()` runs for **every batch of requests**: it reads the `text_input` tensor, applies the chat template, generates, and returns a `text_output` tensor.

## 3️⃣ The manifest

File: [`manifests/triton.yaml`](./manifests/triton.yaml)

| Part | Why |
|---|---|
| `image: nvcr.io/nvidia/tritonserver:26.11-py3` | Official image from NVIDIA's registry (NGC). Contains every backend, which is why it is about 9 GB. `26.11` means November 2026 |
| `pip install torch transformers` at start | The Python backend needs them. 🏭 In production, bake them into your own image instead (see below) |
| `cp /config/... /model_repository/...` | Builds a clean repository folder from the ConfigMap. Triton must not scan the ConfigMap mount directly (see trap below) |
| `tritonserver --model-repository=/model_repository` | Starts Triton and loads every model it finds |
| Ports 8000, 8001, 8002 | HTTP, gRPC, Prometheus metrics |
| Probes on `/v2/health/ready` and `/v2/health/live` | Standard Triton health endpoints |
| `/dev/shm` volume | The Python backend exchanges tensors with the server through shared memory |

### 🪤 Trap: `failed to load model '..data'` and `error: creating server: Internal - failed to load all models`
A ConfigMap mounted as a volume contains hidden folders (`..data`, `..2026_12_16_...`) that Kubernetes uses for updates. If Triton reads that folder directly, it treats them as models, fails to load them, and **exits**. ✅ Fix: copy the files into a clean `emptyDir` at start, as the manifest does.

### 🏭 Production image instead of pip at start
```dockerfile
FROM nvcr.io/nvidia/tritonserver:26.11-py3
RUN pip install --no-cache-dir torch==2.9.1 transformers==4.57.6
```
And keep the model repository in S3: `tritonserver --model-repository=s3://my-bucket/model_repository`.

---

## ▶️ Run the lab step by step

### Step 1: Deploy
```bash
cd labs/05-triton
./scripts/01-deploy.sh
```
The script packs `config.pbtxt` and `model.py` into the ConfigMap `triton-model-repo`, applies the manifest, and waits.
👀 Watch it in a second terminal:
```bash
kubectl -n llm-lab logs -f deploy/triton
```
✅ The log ends with the model table and the three services:
```
I1216 14:36:01.906763 1 model_lifecycle.cc:854] "successfully loaded 'qwen'"
I1216 14:36:01.922154 1 grpc_server.cc:2635] "Started GRPCInferenceService at 0.0.0.0:8001"
I1216 14:36:01.922491 1 http_server.cc:5022] "Started HTTPService at 0.0.0.0:8000"
I1216 14:36:01.963987 1 http_server.cc:421] "Started Metrics Service at 0.0.0.0:8002"
```
💡 Normal messages on a machine without a GPU: `CudaDriverHelper has not been initialized`, `CUDA driver version is insufficient`, `Cannot get CUDA device count`, `Unable to destroy DCGM group`. Triton looks for a GPU, finds none, and continues on CPU. Also normal: pip's `Running pip as the 'root' user` warning.

⏱️ With the image already pulled, the pod is ready in about 70 seconds (about 50 of them are the pip install).

### Step 2: Test
```bash
./scripts/02-test.sh
```
✅ Expected:
```
=== GET /v2: server name, version and extensions ===
{ "name": "triton", "version": "2.75.0", "extensions": [ "classification", "sequence", "model_repository", ... ] }

=== POST /v2/repository/index: models found in the model repository ===
{"name":"qwen","version":"1","state":"READY"}

=== GET /v2/models/qwen/config: the config.pbtxt as Triton understood it ===
{"name":"qwen","backend":"python","input":[{"name":"text_input","data_type":"TYPE_STRING"},{"name":"max_tokens","data_type":"TYPE_INT32"}],"output":[{"name":"text_output","data_type":"TYPE_STRING"}]}

=== POST /v2/models/qwen/generate (same question as Lab 02) ===
{
  "model_name": "qwen",
  "model_version": "1",
  "text_output": "Kubernetes is an open-source platform for managing and deploying containerized applications on a cluster of servers. ..."
}

=== POST /v2/models/qwen/infer: the general tensor API every Triton model has ===
{"name":"text_output","datatype":"BYTES","data":["Sure! Three of the most famous and well-known planets in our solar system are: ..."]}

=== Metrics on port 8002 ===
nv_inference_request_success{model="qwen",version="1"} 2
nv_inference_count{model="qwen",version="1"} 2
nv_inference_exec_count{model="qwen",version="1"} 2
```
🔍 Two ways to call the same model:
- **`/generate`**: simple JSON, the keys match the input names (`text_input`, `max_tokens`). Made for text generation.
- **`/infer`**: the general tensor API every Triton model has (images, audio, tables). You send named tensors with a datatype and a shape.

🔍 See the repository Triton built:
```bash
kubectl -n llm-lab exec deploy/triton -- ls -R //model_repository   # // stops Git Bash on Windows from rewriting the path
```

### Step 3: Cleanup 🧹
```bash
./scripts/03-cleanup.sh
```

---

## ⚖️ Where Triton fits

| | vLLM (Lab 02) | Triton (this lab) |
|---|---|---|
| What it is | An LLM engine with a server | A general inference server that runs many engines |
| Models per server | One | Many, of any type, each with versions |
| API | OpenAI | KServe v2 (+ OpenAI frontend available) |
| LLMs in production | Directly | Through the `vllm` or `tensorrtllm` backend |
| Strength | Simple, fast LLM serving | One platform for every model type, ensembles (pre-processing + model + post-processing) |

## 🏭 What changes in production

- GPU nodes, `instance_group [ { kind: KIND_GPU } ]`, and for LLMs the **vLLM backend** (`tritonserver:<version>-vllm-python-py3`) or the **TensorRT-LLM backend** (`tritonserver:<version>-trtllm-python-py3`) instead of the Python backend.
- Model repository in S3/GCS, with `--model-control-mode=explicit` to load and unload models through the API.
- Triton under KServe: the `kserve-tritonserver` runtime you saw in Lab 03 runs Triton behind an InferenceService.
- Prometheus scraping port 8002, with Grafana dashboards for latency and GPU use.

## 🆘 Troubleshooting

| Symptom | Fix |
|---|---|
| Pod in `ContainerCreating` for a long time | The 9 GB image is downloading. Pre-pull with `./setup/scripts/03-prepull-images.sh --all` |
| `kubectl` returns `Forbidden` or `connection refused` while the image unpacks | The laptop is busy unpacking a very large image. Wait 1 to 2 minutes |
| `failed to load model '..data'` | Triton is reading the ConfigMap mount directly. Use the copy step in the manifest |
| `ModuleNotFoundError: No module named 'torch'` | The pip install failed (no internet?). `kubectl -n llm-lab logs deploy/triton` shows why |
| `unexpected inference input 'xyz'` | The request uses a name that is not in `config.pbtxt`. Names must match exactly |
| Apple Silicon Mac | The image is published for arm64 too. Works, but the first pull is just as large |

## 📚 References

- Triton documentation: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/
- Model repository layout: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html
- Model configuration (`config.pbtxt`): https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html
- Python backend: https://github.com/triton-inference-server/python_backend
- Generate extension (`/generate`): https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/protocol/extension_generate.html
- KServe v2 inference protocol: https://kserve.github.io/website/docs/concepts/architecture/data-plane/v2-protocol
- vLLM backend for Triton: https://github.com/triton-inference-server/vllm_backend
- TensorRT-LLM backend for Triton: https://github.com/triton-inference-server/tensorrtllm_backend
- Triton container release notes: https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/
- Triton images on NGC: https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tritonserver
