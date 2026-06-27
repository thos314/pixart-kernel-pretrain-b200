// Fused kernel-mix + LayerNorm for AlphaKernel inference.
//
// Replaces the memory-bound middle section of `_kernel_proj` / `_kernel_mapping`
// (Gaussian + polynomial kernels -> softmax mix -> LayerNorm) with a single pass.
// The two surrounding matmuls (IP = X @ M^T, out = K_normed @ W2) stay on cuBLAS.
//
// Layout: IP and out are [B, G, L, p] contiguous. One CUDA block processes one
// (b, g, l) row of length p. Internal math is fp32; I/O dtype may be bf16/half/float.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIG(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_F32(x) TORCH_CHECK((x).scalar_type() == at::kFloat, #x " must be float32")

// Round a fp32 value to the I/O dtype and back, to mimic where the PyTorch
// reference materializes bf16/fp16 intermediate tensors (identity for float).
template <typename scalar_t>
__device__ __forceinline__ float io_round(float v) {
    return static_cast<float>(static_cast<scalar_t>(v));
}

__device__ __forceinline__ float warpReduceSum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

// Block reduction; result valid in thread 0. `red` is shared scratch of >=32 floats.
__device__ __forceinline__ float blockReduceSum(float v, float* red) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = warpReduceSum(v);
    if (lane == 0) red[wid] = v;
    __syncthreads();
    int numWarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < numWarps) ? red[lane] : 0.0f;
    if (wid == 0) v = warpReduceSum(v);
    return v;
}

template <typename scalar_t, bool GATED>
__global__ void kernel_mix_ln_kernel(
    const scalar_t* __restrict__ IP,     // [B, G, L, p]
    const float*    __restrict__ X_sq,   // [B, L]
    const float*    __restrict__ M_sq,   // [G, p]
    const float*    __restrict__ gamma,  // [G]
    const float*    __restrict__ poly_c, // [G]
    const float*    __restrict__ w,      // [G, 4]  (already softmaxed)
    const float*    __restrict__ ln_w,   // [p]
    const float*    __restrict__ ln_b,   // [p]
    scalar_t*       __restrict__ out,    // [B, G, L, p]
    int B, int G, int L, int p,
    float inv_D, float inv_scale, float eps)
{
    const long row = blockIdx.x;            // 0 .. B*G*L-1
    const int  l = row % L;
    const int  g = (row / L) % G;
    const int  b = row / ((long)L * G);

    const scalar_t* ip_row  = IP  + row * (long)p;
    scalar_t*       out_row = out + row * (long)p;

    const float  xsq   = X_sq[(long)b * L + l];
    const float* msq_g = M_sq + (long)g * p;
    const float  gam = gamma[g];
    const float  pc  = poly_c[g];
    const float  w0 = w[g * 4 + 0], w1 = w[g * 4 + 1],
                 w2 = w[g * 4 + 2], w3 = w[g * 4 + 3];

    extern __shared__ float km[];           // dynamic shared, size p
    __shared__ float red[32];
    __shared__ float s_mean, s_rstd;

    // 1) compute mixed kernel km[j].  io_round() at each point where the PyTorch
    //    reference materializes a bf16/fp16 tensor, so the fused output stays
    //    consistent with the existing (non-fused) pipeline.
    for (int j = threadIdx.x; j < p; j += blockDim.x) {
        float ip   = static_cast<float>(ip_row[j]);
        float dist = io_round<scalar_t>(xsq + msq_g[j] - 2.0f * ip);
        float kg   = io_round<scalar_t>(expf(io_round<scalar_t>(-gam * dist * inv_D)));
        float pb   = io_round<scalar_t>(ip * inv_scale + pc);
        float pb2  = io_round<scalar_t>(pb * pb);
        float pb3  = io_round<scalar_t>(pb2 * pb);
        float kmix = io_round<scalar_t>(w0 * kg + w1 * pb + w2 * pb2 + w3 * pb3);
        // v2 (GATED): 用原始内积 ip 逐元素门控 K 再 LN (SwiGLU 风格); v1: 直接 LN(kmix)
        km[j]      = GATED ? io_round<scalar_t>(ip * kmix) : kmix;
    }
    __syncthreads();

    // 2) LayerNorm over p (two-pass, biased variance — matches torch.nn.LayerNorm)
    float lsum = 0.0f;
    for (int j = threadIdx.x; j < p; j += blockDim.x) lsum += km[j];
    float tsum = blockReduceSum(lsum, red);
    if (threadIdx.x == 0) s_mean = tsum / p;
    __syncthreads();
    float mean = s_mean;

    float lvar = 0.0f;
    for (int j = threadIdx.x; j < p; j += blockDim.x) {
        float d = km[j] - mean;
        lvar += d * d;
    }
    float tvar = blockReduceSum(lvar, red);
    if (threadIdx.x == 0) s_rstd = rsqrtf(tvar / p + eps);
    __syncthreads();
    float rstd = s_rstd;

    // 3) normalize + affine
    for (int j = threadIdx.x; j < p; j += blockDim.x) {
        float v = (km[j] - mean) * rstd;
        out_row[j] = static_cast<scalar_t>(v * ln_w[j] + ln_b[j]);
    }
}

// ── Backward: grad of K_normed w.r.t. (IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b)
// One block per (b,g,l) row. Recomputes forward intermediates, then accumulates.
// Param grads (dX_sq, dM_sq, dgamma, dpoly_c, dw, dln_w, dln_b) use atomicAdd into
// fp32 buffers (must be zero-initialized by caller). dIP is written per-element.
template <typename scalar_t, bool GATED>
__global__ void kernel_mix_ln_backward_kernel(
    const scalar_t* __restrict__ g_out,  // [B,G,L,p]  dK_normed
    const scalar_t* __restrict__ IP,     // [B,G,L,p]
    const float*    __restrict__ X_sq,   // [B,L]
    const float*    __restrict__ M_sq,   // [G,p]
    const float*    __restrict__ gamma,  // [G]
    const float*    __restrict__ poly_c, // [G]
    const float*    __restrict__ w,      // [G,4] (softmaxed)
    const float*    __restrict__ ln_w,   // [p]
    scalar_t*       __restrict__ dIP,    // [B,G,L,p]  out
    float*          __restrict__ dX_sq,  // [B,L]  out (atomic)
    float*          __restrict__ dM_sq,  // [G,p]  out (atomic)
    float*          __restrict__ dgamma, // [G]    out (atomic)
    float*          __restrict__ dpoly_c,// [G]    out (atomic)
    float*          __restrict__ dw,     // [G,4]  out (atomic)
    float*          __restrict__ dln_w,  // [p]    out (atomic)
    float*          __restrict__ dln_b,  // [p]    out (atomic)
    int B, int G, int L, int p,
    float inv_D, float inv_scale, float eps)
{
    const long row = blockIdx.x;
    const int  l = row % L;
    const int  g = (row / L) % G;
    const int  b = row / ((long)L * G);

    const scalar_t* ip_row   = IP    + row * (long)p;
    const scalar_t* gout_row = g_out + row * (long)p;
    scalar_t*       dip_row  = dIP   + row * (long)p;

    const float  xsq   = X_sq[(long)b * L + l];
    const float* msq_g = M_sq + (long)g * p;
    const float  gam = gamma[g], pc = poly_c[g];
    const float  w0 = w[g*4+0], w1 = w[g*4+1], w2 = w[g*4+2], w3 = w[g*4+3];

    extern __shared__ float km[];        // size p
    __shared__ float red[32];
    __shared__ float s_mean, s_rstd, s_mdy, s_mdyy;

    // pass 1: km[j], mean
    float lsum = 0.0f;
    for (int j = threadIdx.x; j < p; j += blockDim.x) {
        float ip   = static_cast<float>(ip_row[j]);
        float dist = xsq + msq_g[j] - 2.0f * ip;
        float kg   = expf(-gam * dist * inv_D);
        float pb   = ip * inv_scale + pc;
        float kmix = w0 * kg + w1 * pb + w2 * pb * pb + w3 * pb * pb * pb;
        km[j] = GATED ? ip * kmix : kmix;     // LN 的输入 (v2 门控后)
        lsum += km[j];
    }
    __syncthreads();
    float t = blockReduceSum(lsum, red);
    if (threadIdx.x == 0) s_mean = t / p;
    __syncthreads();
    float mean = s_mean;

    // pass 2: var -> rstd
    float lvar = 0.0f;
    for (int j = threadIdx.x; j < p; j += blockDim.x) { float d = km[j] - mean; lvar += d * d; }
    __syncthreads();
    t = blockReduceSum(lvar, red);
    if (threadIdx.x == 0) s_rstd = rsqrtf(t / p + eps);
    __syncthreads();
    float rstd = s_rstd;

    // pass 3: mean_dy, mean_dy_y  (dy = g_out * ln_w ; y = (km-mean)*rstd)
    float sdy = 0.0f, sdyy = 0.0f;
    for (int j = threadIdx.x; j < p; j += blockDim.x) {
        float y  = (km[j] - mean) * rstd;
        float dy = static_cast<float>(gout_row[j]) * ln_w[j];
        sdy += dy; sdyy += dy * y;
    }
    __syncthreads();
    t = blockReduceSum(sdy, red);  if (threadIdx.x == 0) s_mdy = t / p;
    __syncthreads();
    t = blockReduceSum(sdyy, red); if (threadIdx.x == 0) s_mdyy = t / p;
    __syncthreads();
    float mean_dy = s_mdy, mean_dy_y = s_mdyy;

    // pass 4: per-element grads + partial sums for param grads
    float p_dXsq=0, p_dgam=0, p_dpc=0, p_dw0=0, p_dw1=0, p_dw2=0, p_dw3=0;
    for (int j = threadIdx.x; j < p; j += blockDim.x) {
        float ip   = static_cast<float>(ip_row[j]);
        float dist = xsq + msq_g[j] - 2.0f * ip;
        float kg   = expf(-gam * dist * inv_D);
        float pb   = ip * inv_scale + pc;
        float pb2  = pb * pb, pb3 = pb2 * pb;
        float kmix = w0 * kg + w1 * pb + w2 * pb2 + w3 * pb3;   // 门控前的 mix 值
        float y    = (km[j] - mean) * rstd;
        float go   = static_cast<float>(gout_row[j]);
        float dy   = go * ln_w[j];

        // grad 到 LN 输入 (= km[j], v2 下是门控后的值)
        float dkgated = rstd * (dy - mean_dy - y * mean_dy_y);
        // 门控拆分: km = ip * kmix  =>  dkmix = dkgated*ip,  dip 多一条 dkgated*kmix
        float dkm, dip_gate;
        if (GATED) { dkm = dkgated * ip; dip_gate = dkgated * kmix; }
        else       { dkm = dkgated;      dip_gate = 0.0f; }
        float dkg  = dkm * w0;
        float dpb  = dkm * (w1 + 2.0f * w2 * pb + 3.0f * w3 * pb2);
        float d_dist = dkg * kg * (-gam * inv_D);

        dip_row[j] = static_cast<scalar_t>(-2.0f * d_dist + dpb * inv_scale + dip_gate);
        atomicAdd(&dM_sq[(long)g * p + j], d_dist);
        atomicAdd(&dln_w[j], go * y);
        atomicAdd(&dln_b[j], go);

        p_dXsq += d_dist;
        p_dgam += dkg * kg * (-dist * inv_D);
        p_dpc  += dpb;
        p_dw0  += dkm * kg;  p_dw1 += dkm * pb;  p_dw2 += dkm * pb2;  p_dw3 += dkm * pb3;
    }
    // reduce partials -> one atomicAdd each
    #define REDUCE_ATOMIC(val, dst) \
        __syncthreads(); { float r = blockReduceSum((val), red); \
        if (threadIdx.x == 0) atomicAdd((dst), r); }
    REDUCE_ATOMIC(p_dXsq, &dX_sq[(long)b * L + l]);
    REDUCE_ATOMIC(p_dgam, &dgamma[g]);
    REDUCE_ATOMIC(p_dpc,  &dpoly_c[g]);
    REDUCE_ATOMIC(p_dw0,  &dw[g*4+0]);
    REDUCE_ATOMIC(p_dw1,  &dw[g*4+1]);
    REDUCE_ATOMIC(p_dw2,  &dw[g*4+2]);
    REDUCE_ATOMIC(p_dw3,  &dw[g*4+3]);
    #undef REDUCE_ATOMIC
}

// 按运行时 gated 选 GATED 模板实例 (v1=false / v2=true), 避免重复长参数表。
template <typename scalar_t>
static void run_fwd(bool gated, const dim3& grid, int threads, size_t shmem, cudaStream_t stream,
    const scalar_t* IP, const float* X_sq, const float* M_sq, const float* gamma,
    const float* poly_c, const float* w, const float* ln_w, const float* ln_b,
    scalar_t* out, int B, int G, int L, int p, float inv_D, float inv_scale, float eps) {
    if (gated)
        kernel_mix_ln_kernel<scalar_t, true ><<<grid, threads, shmem, stream>>>(
            IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b, out, B, G, L, p, inv_D, inv_scale, eps);
    else
        kernel_mix_ln_kernel<scalar_t, false><<<grid, threads, shmem, stream>>>(
            IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b, out, B, G, L, p, inv_D, inv_scale, eps);
}

template <typename scalar_t>
static void run_bwd(bool gated, const dim3& grid, int threads, size_t shmem, cudaStream_t stream,
    const scalar_t* g_out, const scalar_t* IP, const float* X_sq, const float* M_sq,
    const float* gamma, const float* poly_c, const float* w, const float* ln_w,
    scalar_t* dIP, float* dX_sq, float* dM_sq, float* dgamma, float* dpoly_c, float* dw,
    float* dln_w, float* dln_b, int B, int G, int L, int p, float inv_D, float inv_scale, float eps) {
    if (gated)
        kernel_mix_ln_backward_kernel<scalar_t, true ><<<grid, threads, shmem, stream>>>(
            g_out, IP, X_sq, M_sq, gamma, poly_c, w, ln_w, dIP, dX_sq, dM_sq, dgamma,
            dpoly_c, dw, dln_w, dln_b, B, G, L, p, inv_D, inv_scale, eps);
    else
        kernel_mix_ln_backward_kernel<scalar_t, false><<<grid, threads, shmem, stream>>>(
            g_out, IP, X_sq, M_sq, gamma, poly_c, w, ln_w, dIP, dX_sq, dM_sq, dgamma,
            dpoly_c, dw, dln_w, dln_b, B, G, L, p, inv_D, inv_scale, eps);
}

torch::Tensor kernel_mix_ln(
    torch::Tensor IP,      // [B, G, L, p]  (bf16/half/float)
    torch::Tensor X_sq,    // [B, L]        float32
    torch::Tensor M_sq,    // [G, p]        float32
    torch::Tensor gamma,   // [G]           float32
    torch::Tensor poly_c,  // [G]           float32
    torch::Tensor w,       // [G, 4]        float32 (softmaxed)
    torch::Tensor ln_w,    // [p]           float32
    torch::Tensor ln_b,    // [p]           float32
    double in_feat, double eps, bool gated)
{
    CHECK_CUDA(IP); CHECK_CONTIG(IP);
    CHECK_CUDA(X_sq); CHECK_F32(X_sq);
    CHECK_CUDA(M_sq); CHECK_F32(M_sq);
    CHECK_F32(gamma); CHECK_F32(poly_c); CHECK_F32(w);
    CHECK_F32(ln_w);  CHECK_F32(ln_b);
    TORCH_CHECK(IP.dim() == 4, "IP must be [B,G,L,p]");

    const int B = IP.size(0), G = IP.size(1), L = IP.size(2), p = IP.size(3);
    TORCH_CHECK(X_sq.numel() == (long)B * L, "X_sq shape");
    TORCH_CHECK(M_sq.numel() == (long)G * p, "M_sq shape");
    TORCH_CHECK(w.size(0) == G && w.size(1) == 4, "w must be [G,4]");
    TORCH_CHECK(ln_w.numel() == p && ln_b.numel() == p, "ln params must be [p]");

    auto out = torch::empty_like(IP);
    const long nrows = (long)B * G * L;
    if (nrows == 0) return out;

    int threads = p < 128 ? p : 128;
    threads = ((threads + 31) / 32) * 32;          // round up to warp
    if (threads < 32) threads = 32;
    if (threads > 1024) threads = 1024;
    const dim3 grid((unsigned)nrows);
    const size_t shmem = (size_t)p * sizeof(float);

    const float inv_D     = (float)(1.0 / in_feat);
    const float inv_scale = (float)(1.0 / std::sqrt(in_feat));

    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_SWITCH(IP.scalar_type(), "kernel_mix_ln",
        AT_DISPATCH_CASE(at::kFloat, [&] {
            run_fwd<float>(gated, grid, threads, shmem, stream,
                IP.data_ptr<float>(), X_sq.data_ptr<float>(), M_sq.data_ptr<float>(),
                gamma.data_ptr<float>(), poly_c.data_ptr<float>(), w.data_ptr<float>(),
                ln_w.data_ptr<float>(), ln_b.data_ptr<float>(),
                out.data_ptr<float>(), B, G, L, p, inv_D, inv_scale, (float)eps);
        })
        AT_DISPATCH_CASE(at::kHalf, [&] {
            using h = at::Half;
            run_fwd<h>(gated, grid, threads, shmem, stream,
                IP.data_ptr<h>(), X_sq.data_ptr<float>(), M_sq.data_ptr<float>(),
                gamma.data_ptr<float>(), poly_c.data_ptr<float>(), w.data_ptr<float>(),
                ln_w.data_ptr<float>(), ln_b.data_ptr<float>(),
                out.data_ptr<h>(), B, G, L, p, inv_D, inv_scale, (float)eps);
        })
        AT_DISPATCH_CASE(at::kBFloat16, [&] {
            using bh = at::BFloat16;
            run_fwd<bh>(gated, grid, threads, shmem, stream,
                IP.data_ptr<bh>(), X_sq.data_ptr<float>(), M_sq.data_ptr<float>(),
                gamma.data_ptr<float>(), poly_c.data_ptr<float>(), w.data_ptr<float>(),
                ln_w.data_ptr<float>(), ln_b.data_ptr<float>(),
                out.data_ptr<bh>(), B, G, L, p, inv_D, inv_scale, (float)eps);
        })
    );
    return out;
}

std::vector<torch::Tensor> kernel_mix_ln_backward(
    torch::Tensor g_out,   // [B,G,L,p]  (bf16/half/float)
    torch::Tensor IP,      // [B,G,L,p]
    torch::Tensor X_sq,    // [B,L]   f32
    torch::Tensor M_sq,    // [G,p]   f32
    torch::Tensor gamma,   // [G]     f32
    torch::Tensor poly_c,  // [G]     f32
    torch::Tensor w,       // [G,4]   f32 (softmaxed)
    torch::Tensor ln_w,    // [p]     f32
    double in_feat, double eps, bool gated)
{
    CHECK_CUDA(IP); CHECK_CONTIG(IP); CHECK_CUDA(g_out); CHECK_CONTIG(g_out);
    CHECK_F32(X_sq); CHECK_F32(M_sq); CHECK_F32(gamma); CHECK_F32(poly_c);
    CHECK_F32(w); CHECK_F32(ln_w);
    TORCH_CHECK(IP.dim() == 4, "IP must be [B,G,L,p]");

    const int B = IP.size(0), G = IP.size(1), L = IP.size(2), p = IP.size(3);
    auto fopt = torch::TensorOptions().dtype(at::kFloat).device(IP.device());

    auto dIP     = torch::empty_like(IP);
    auto dX_sq   = torch::zeros({B, L},  fopt);
    auto dM_sq   = torch::zeros({G, p},  fopt);
    auto dgamma  = torch::zeros({G},     fopt);
    auto dpoly_c = torch::zeros({G},     fopt);
    auto dw      = torch::zeros({G, 4},  fopt);
    auto dln_w   = torch::zeros({p},     fopt);
    auto dln_b   = torch::zeros({p},     fopt);

    const long nrows = (long)B * G * L;
    if (nrows == 0)
        return {dIP, dX_sq, dM_sq, dgamma, dpoly_c, dw, dln_w, dln_b};

    int threads = p < 128 ? p : 128;
    threads = ((threads + 31) / 32) * 32;
    if (threads < 32) threads = 32;
    if (threads > 1024) threads = 1024;
    const dim3 grid((unsigned)nrows);
    const size_t shmem = (size_t)p * sizeof(float);
    const float inv_D     = (float)(1.0 / in_feat);
    const float inv_scale = (float)(1.0 / std::sqrt(in_feat));
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_SWITCH(IP.scalar_type(), "kernel_mix_ln_backward",
        AT_DISPATCH_CASE(at::kFloat, [&] {
            run_bwd<float>(gated, grid, threads, shmem, stream,
                g_out.data_ptr<float>(), IP.data_ptr<float>(),
                X_sq.data_ptr<float>(), M_sq.data_ptr<float>(),
                gamma.data_ptr<float>(), poly_c.data_ptr<float>(), w.data_ptr<float>(),
                ln_w.data_ptr<float>(), dIP.data_ptr<float>(),
                dX_sq.data_ptr<float>(), dM_sq.data_ptr<float>(), dgamma.data_ptr<float>(),
                dpoly_c.data_ptr<float>(), dw.data_ptr<float>(),
                dln_w.data_ptr<float>(), dln_b.data_ptr<float>(),
                B, G, L, p, inv_D, inv_scale, (float)eps);
        })
        AT_DISPATCH_CASE(at::kHalf, [&] {
            using h = at::Half;
            run_bwd<h>(gated, grid, threads, shmem, stream,
                g_out.data_ptr<h>(), IP.data_ptr<h>(),
                X_sq.data_ptr<float>(), M_sq.data_ptr<float>(),
                gamma.data_ptr<float>(), poly_c.data_ptr<float>(), w.data_ptr<float>(),
                ln_w.data_ptr<float>(), dIP.data_ptr<h>(),
                dX_sq.data_ptr<float>(), dM_sq.data_ptr<float>(), dgamma.data_ptr<float>(),
                dpoly_c.data_ptr<float>(), dw.data_ptr<float>(),
                dln_w.data_ptr<float>(), dln_b.data_ptr<float>(),
                B, G, L, p, inv_D, inv_scale, (float)eps);
        })
        AT_DISPATCH_CASE(at::kBFloat16, [&] {
            using bh = at::BFloat16;
            run_bwd<bh>(gated, grid, threads, shmem, stream,
                g_out.data_ptr<bh>(), IP.data_ptr<bh>(),
                X_sq.data_ptr<float>(), M_sq.data_ptr<float>(),
                gamma.data_ptr<float>(), poly_c.data_ptr<float>(), w.data_ptr<float>(),
                ln_w.data_ptr<float>(), dIP.data_ptr<bh>(),
                dX_sq.data_ptr<float>(), dM_sq.data_ptr<float>(), dgamma.data_ptr<float>(),
                dpoly_c.data_ptr<float>(), dw.data_ptr<float>(),
                dln_w.data_ptr<float>(), dln_b.data_ptr<float>(),
                B, G, L, p, inv_D, inv_scale, (float)eps);
        })
    );
    return {dIP, dX_sq, dM_sq, dgamma, dpoly_c, dw, dln_w, dln_b};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.def("kernel_mix_ln", &kernel_mix_ln,
          "Fused Gaussian/polynomial kernel mix + LayerNorm (CUDA); gated=true → v2 LN(IP⊙K)",
          py::arg("IP"), py::arg("X_sq"), py::arg("M_sq"), py::arg("gamma"),
          py::arg("poly_c"), py::arg("w"), py::arg("ln_w"), py::arg("ln_b"),
          py::arg("in_feat"), py::arg("eps"), py::arg("gated") = false);
    m.def("kernel_mix_ln_backward", &kernel_mix_ln_backward,
          "Backward of fused kernel mix + LayerNorm (CUDA); gated=true → v2",
          py::arg("g_out"), py::arg("IP"), py::arg("X_sq"), py::arg("M_sq"),
          py::arg("gamma"), py::arg("poly_c"), py::arg("w"), py::arg("ln_w"),
          py::arg("in_feat"), py::arg("eps"), py::arg("gated") = false);
}
