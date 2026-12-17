# Quantization and serving models

**Why it matters:** smaller weights mean cheaper hardware and, for LLMs, faster tokens. And a web endpoint that reloads the model per request doesn't survive real traffic.

## Quantization ladder
| Step | Size vs fp32 | Notes |
|---|---|---|
| cast to bf16/fp16 | 2× smaller | nearly lossless; start here on GPU |
| int8 weight-only | 4× smaller | small quality cost |
| int4 weight-only | ~8× smaller | needs care (group-wise scales); great for LLM decode |

- **Weight-only** quantization stores weights in low precision and dequantizes them for the matmul. For LLM decoding, which is **memory-bandwidth bound**, fewer bytes per weight means more tokens per second.
- **Library:** `torchao` (`quantize_(model, Int8WeightOnlyConfig())`, int4, float8) is where PyTorch quantization lives now. `torch.ao.quantization` is legacy.
- **LLM-specific formats:** bitsandbytes 4/8-bit (fine-tuning), **GPTQ/AWQ** (GPU serving), **GGUF** (llama.cpp/Ollama, CPU and laptops).
- Always measure quality after quantizing, on your own task.

## Serving a classic model
A FastAPI app that **loads the model once at startup**, not per request:
```python
@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model().eval()
    yield
app = FastAPI(lifespan=lifespan)

@app.post("/predict")
def predict(req: Req):
    with torch.inference_mode():
        return {"y": app.state.model(to_tensor(req)).tolist()}
```
- `model.eval()` + `torch.inference_mode()` on every request.
- High traffic: **batch requests** together, since a GPU does 32 inputs almost as fast as 1.

## Bigger serving options
- **LLMs:** a dedicated engine — **vLLM** or SGLang — with continuous batching, a paged KV cache and an OpenAI-compatible API (LLM serving lessons).
- **High-throughput classic models:** ONNX Runtime / TensorRT, Triton Inference Server, LitServe, Ray Serve.

## Exam traps
- Loading the model inside the request handler.
- Serving in `train()` mode: Dropout makes predictions random.
- int4 is about 8× smaller than fp32, but only 4× smaller than bf16.
- `torch.ao.quantization` for new projects (use torchao).

## Recap
- bf16 first, then int8/int4 weight-only via torchao.
- GPTQ/AWQ for GPU LLM serving, GGUF for llama.cpp.
- Load once, eval + inference_mode, batch under load.
