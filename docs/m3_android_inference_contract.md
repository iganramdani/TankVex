# TankVex M3 Android Inference Benchmark Contract (`tract` vs ONNX Runtime Mobile)

## 1. Runtime & Model Scope
- **Exported Model:** `TankActorNet` ONLY (fog-safe egocentric Set-Based Entity Encoder + `GRUCell(128)` + 4 multi-discrete heads).
- **Never Exported:** `TankCentralCriticNet` (training-only CTDE value network).
- **Cadence & Batch:** 5 Hz decision cadence (every 6 simulation ticks at 30 Hz), fixed `batch_size = 20` (all 10v10 tanks evaluated in one batched forward pass).
- **Target Device Class:** MediaTek Helio G85 / 4 GB RAM (`arm64-v8a`, Android 12+, 16 KB ELF page alignment).

## 2. Hard Latency & Size Gates
| Metric | Target Gate | Measurement Protocol |
|---|---|---|
| Batch-20 Actor Latency (`p50`) | `< 3.5 ms` | 200 measured steps after 30 warmup steps, 1–2 CPU threads |
| Batch-20 Actor Latency (`p95`) | `< 5.0 ms` | Worst-case thermal steady state (must stay < 15% of 200 ms decision window) |
| Model File Size (FP32 ONNX) | `< 1.0 MB` | Uncompressed `.onnx` |
| Model File Size (INT8 QDQ / Dynamic) | `< 300 KB` | Per-channel INT8 weights on Linear/MatMul/GRU |
| Numerical Parity (PyTorch vs Runtime) | `max_abs_diff < 1e-4` (FP32) | Verified on fixed seed=42 dummy batch before every release |

## 3. Runtime Comparison Matrix (`tract` vs ONNX Runtime Mobile)
1. **`tract-onnx` (Pure Rust, Zero JNI/C++ Runtime Overhead):**
   - Pros: compiles directly into `libtank_ffi.so` (`arm64-v8a`), tiny APK delta (~2–3 MB), zero Kotlin-to-C++ tensor marshaling, 16 KB ELF alignment inherited automatically from Rust NDK build.
   - Risk to benchmark in M4/M5: `GRUCell` + `LayerNorm` + `GELU` SIMD lowering speed on Cortex-A75/A55 vs ORT.
2. **ONNX Runtime Mobile (`onnxruntime-android`):**
   - Pros: mature NEON FP32/INT8 kernels for MatMul/GEMM/GRU, fast XNNPACK/CPU execution provider.
   - Risk: larger AAR size (~5–8 MB) and separate native shared library lifecycle alongside `libtank_ffi.so`.

## 4. Quantization & Fallback Plan
- **Default:** FP32 `TankActorNet` (`~115K` params, `~460 KB` ONNX) if `p95 < 5.0 ms` on Helio G85.
- **If `p95 >= 5.0 ms`:** Apply INT8 dynamic/QDQ quantization on `Linear` + `GRUCell` weights (keeping `LayerNorm` and final logits in FP32) and verify policy KL divergence `< 0.01` against FP32 on the M2/M4 benchmark suite.
- **Zero-GC Rule:** Preallocate all 8 input tensors (`self`, `terrain`, `ally`, `ally_mask`, `enemy`, `enemy_mask`, `global`, `h_in`) and 5 output tensors once at match start; reuse pointers in-place every 6 ticks.
