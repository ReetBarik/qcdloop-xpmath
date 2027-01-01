// Short FP32 / FP64 FMA peak bench for the FP-skew gap study.
// Each thread keeps eight independent accumulators in registers.
// FP32 multipliers are loaded from device memory and each accumulator is
// stored, so nvcc cannot collapse the eight FP32 chains into one.
// Reports achieved TFLOPS. Does not change QCDLoop drivers.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(call)                                                            \
  do {                                                                         \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
                   cudaGetErrorString(err__));                                 \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

__global__ void fma_fp32(float *out, const float *coeff, int iters) {
  const float b0 = coeff[0];
  const float b1 = coeff[1];
  const float b2 = coeff[2];
  const float b3 = coeff[3];
  const float b4 = coeff[4];
  const float b5 = coeff[5];
  const float b6 = coeff[6];
  const float b7 = coeff[7];
  const float c0 = coeff[8];
  const float c1 = coeff[9];
  const float c2 = coeff[10];
  const float c3 = coeff[11];
  const float c4 = coeff[12];
  const float c5 = coeff[13];
  const float c6 = coeff[14];
  const float c7 = coeff[15];
  float a0 = 1.0000001f + 0.0000001f * threadIdx.x;
  float a1 = 1.0000002f;
  float a2 = 1.0000003f;
  float a3 = 1.0000004f;
  float a4 = 1.0000005f;
  float a5 = 1.0000006f;
  float a6 = 1.0000007f;
  float a7 = 1.0000008f;
  for (int i = 0; i < iters; ++i) {
    a0 = fmaf(a0, b0, c0);
    a1 = fmaf(a1, b1, c1);
    a2 = fmaf(a2, b2, c2);
    a3 = fmaf(a3, b3, c3);
    a4 = fmaf(a4, b4, c4);
    a5 = fmaf(a5, b5, c5);
    a6 = fmaf(a6, b6, c6);
    a7 = fmaf(a7, b7, c7);
  }
  const int n = blockDim.x * gridDim.x;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  out[idx + 0 * n] = a0;
  out[idx + 1 * n] = a1;
  out[idx + 2 * n] = a2;
  out[idx + 3 * n] = a3;
  out[idx + 4 * n] = a4;
  out[idx + 5 * n] = a5;
  out[idx + 6 * n] = a6;
  out[idx + 7 * n] = a7;
}

__global__ void fma_fp64(double *out, int iters) {
  double a0 = 1.0000001 + 0.0000001 * threadIdx.x;
  double a1 = 1.0000002;
  double a2 = 1.0000003;
  double a3 = 1.0000004;
  double a4 = 1.0000005;
  double a5 = 1.0000006;
  double a6 = 1.0000007;
  double a7 = 1.0000008;
  double b = 0.9999999;
  double c = 0.0000001;
  for (int i = 0; i < iters; ++i) {
    a0 = fma(a0, b, c);
    a1 = fma(a1, b, c);
    a2 = fma(a2, b, c);
    a3 = fma(a3, b, c);
    a4 = fma(a4, b, c);
    a5 = fma(a5, b, c);
    a6 = fma(a6, b, c);
    a7 = fma(a7, b, c);
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] =
      a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

static float time_fp32(float *d, const float *coeff, int grid, int block,
                       int iters) {
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  fma_fp32<<<grid, block>>>(d, coeff, 8);
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaEventRecord(start));
  fma_fp32<<<grid, block>>>(d, coeff, iters);
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CHECK(cudaEventElapsedTime(&ms, start, stop));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  return ms;
}

static float time_fp64(double *d, int grid, int block, int iters) {
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  fma_fp64<<<grid, block>>>(d, 8);
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaEventRecord(start));
  fma_fp64<<<grid, block>>>(d, iters);
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CHECK(cudaEventElapsedTime(&ms, start, stop));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  return ms;
}

int main(int argc, char **argv) {
  int iters = 1 << 18;
  if (argc > 1) {
    iters = std::atoi(argv[1]);
  }
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  int block = 256;
  int grid = prop.multiProcessorCount * 8;
  int n = grid * block;
  std::printf("device=%s cc=%d.%d sms=%d grid=%d block=%d threads=%d iters=%d\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount, grid,
              block, n, iters);

  float h_cf[16];
  for (int i = 0; i < 8; ++i) {
    h_cf[i] = 0.9999991f - 0.0000001f * i;
    h_cf[i + 8] = 0.0000001f + 0.00000001f * i;
  }

  float *d_f = nullptr;
  double *d_d = nullptr;
  float *d_cf = nullptr;
  CHECK(cudaMalloc(&d_f, 8 * n * sizeof(float)));
  CHECK(cudaMalloc(&d_d, n * sizeof(double)));
  CHECK(cudaMalloc(&d_cf, 16 * sizeof(float)));
  CHECK(cudaMemcpy(d_cf, h_cf, 16 * sizeof(float), cudaMemcpyHostToDevice));

  float best_fp32_ms = 1.0e30f;
  float best_fp64_ms = 1.0e30f;
  for (int r = 0; r < 5; ++r) {
    float ms32 = time_fp32(d_f, d_cf, grid, block, iters);
    float ms64 = time_fp64(d_d, grid, block, iters);
    if (ms32 < best_fp32_ms) best_fp32_ms = ms32;
    if (ms64 < best_fp64_ms) best_fp64_ms = ms64;
    std::printf("repeat=%d fp32_ms=%.6f fp64_ms=%.6f\n", r, ms32, ms64);
  }

  // 8 FMAs per iteration, 2 flops per FMA.
  double flops_per_thread = 8.0 * 2.0 * (double)iters;
  double total_flops = flops_per_thread * (double)n;
  double fp32_tflops = (total_flops / (best_fp32_ms * 1.0e-3)) / 1.0e12;
  double fp64_tflops = (total_flops / (best_fp64_ms * 1.0e-3)) / 1.0e12;
  double ratio = fp32_tflops / fp64_tflops;
  std::printf("achieved_fp32_tflops=%.6f\n", fp32_tflops);
  std::printf("achieved_fp64_tflops=%.6f\n", fp64_tflops);
  std::printf("achieved_fp32_over_fp64=%.6f\n", ratio);
  std::printf("best_fp32_ms=%.6f\n", best_fp32_ms);
  std::printf("best_fp64_ms=%.6f\n", best_fp64_ms);

  CHECK(cudaFree(d_f));
  CHECK(cudaFree(d_d));
  CHECK(cudaFree(d_cf));
  return 0;
}
