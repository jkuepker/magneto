// core/hip/blaslt.cpp — Deterministic hipBLASLt Context (HIPBLAS_COMPUTE_32F + pinned algo cache + 64 MiB WS).
//
// Row-major to column-major transposition equivalence:
//   Row-major: C_rm[M, N] = alpha * op_A(A_rm) @ op_B(B_rm) + beta * C_rm
//   Transposed (col-major): C_cm[N, M] = alpha * (op_B(B_rm))^T @ (op_A(A_rm))^T + beta * C_cm
//   Therefore:
//     - hipBLASLt operand A = our `b` (col-major rows = m_bl = N, inner = K)
//       * trans_b == false (`b` is [K, N] rm => [N, K] cm): op1 = HIPBLAS_OP_N, rows = N, cols = K, ld = N
//       * trans_b == true  (`b` is [N, K] rm => [K, N] cm): op1 = HIPBLAS_OP_T, rows = K, cols = N, ld = K
//     - hipBLASLt operand B = our `a` (col-major cols = n_bl = M, inner = K)
//       * trans_a == false (`a` is [M, K] rm => [K, M] cm): op2 = HIPBLAS_OP_N, rows = K, cols = M, ld = K
//       * trans_a == true  (`a` is [K, M] rm => [M, K] cm): op2 = HIPBLAS_OP_T, rows = M, cols = K, ld = M
//     - hipBLASLt operand C/D = our `c_out` ([M, N] rm => [N, M] cm): rows = N, cols = M, ld = N
//   FP8 Scale mapping (follows operand swap!):
//     - `scale_b` -> HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER + A_SCALE_MODE (scalar F32 or outer-vec[N])
//     - `scale_a` -> HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER + B_SCALE_MODE (scalar F32 or outer-vec[M])

#include "hip_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace magneto::hip_detail {

#ifdef MAGNETO_ENABLE_HIP

namespace {

static_assert(sizeof(hipblasOperation_t) == sizeof(int32_t),
              "hipblasOperation_t must match 32-bit attribute size");
static_assert(sizeof(hipblasLtMatmulMatrixScale_t) == sizeof(int32_t),
              "hipblasLtMatmulMatrixScale_t must match 32-bit attribute size");

struct MatmulDescGuard {
    hipblasLtMatmulDesc_t desc = nullptr;
    ~MatmulDescGuard() noexcept {
        if (desc != nullptr) (void)hipblasLtMatmulDescDestroy(desc);
    }
};

struct MatrixLayoutGuard {
    hipblasLtMatrixLayout_t layout = nullptr;
    ~MatrixLayoutGuard() noexcept {
        if (layout != nullptr) (void)hipblasLtMatrixLayoutDestroy(layout);
    }
};

struct PreferenceGuard {
    hipblasLtMatmulPreference_t pref = nullptr;
    ~PreferenceGuard() noexcept {
        if (pref != nullptr) (void)hipblasLtMatmulPreferenceDestroy(pref);
    }
};

struct AlgoCacheKey {
    uint32_t m              = 0;
    uint32_t n              = 0;
    uint32_t k              = 0;
    uint32_t batch_count    = 1;
    uint64_t stride_a_elems = 0;
    uint64_t stride_b_elems = 0;
    uint64_t stride_c_elems = 0;
    uint16_t a_type         = 0; // row-major A hipDataType
    uint16_t b_type         = 0; // row-major B hipDataType
    uint16_t c_type         = 0; // row-major C/D hipDataType
    uint8_t  trans_a        = 0;
    uint8_t  trans_b        = 0;
    uint8_t  scale_mode_a   = 0; // 0=none, 1=scalar_32f, 2=outer_vec_32f (row-major A -> hipBLASLt B)
    uint8_t  scale_mode_b   = 0; // 0=none, 1=scalar_32f, 2=outer_vec_32f (row-major B -> hipBLASLt A)
    uint8_t  beta_nonzero   = 0;
    uint32_t ldc            = 0; // C row stride (elements); == n for contiguous output

    bool operator==(const AlgoCacheKey&) const noexcept = default;
};

struct AlgoCacheKeyHash {
    size_t operator()(const AlgoCacheKey& k) const noexcept {
        auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        };
        uint64_t h = (static_cast<uint64_t>(k.m) << 32) | k.n;
        h = mix(h, (static_cast<uint64_t>(k.k) << 32) | k.batch_count);
        h = mix(h, k.stride_a_elems);
        h = mix(h, k.stride_b_elems);
        h = mix(h, k.stride_c_elems);
        uint64_t meta = (static_cast<uint64_t>(k.a_type) << 48) |
                        (static_cast<uint64_t>(k.b_type) << 32) |
                        (static_cast<uint64_t>(k.c_type) << 16) |
                        (static_cast<uint64_t>(k.trans_a) << 15) |
                        (static_cast<uint64_t>(k.trans_b) << 14) |
                        (static_cast<uint64_t>(k.scale_mode_a) << 10) |
                        (static_cast<uint64_t>(k.scale_mode_b) << 6) |
                        static_cast<uint64_t>(k.beta_nonzero);
        h = mix(h, meta);
        h = mix(h, k.ldc);
        return static_cast<size_t>(h);
    }
};

struct CachedAlgo {
    hipblasLtMatmulAlgo_t algo{};
    size_t                workspace_size = 0;
};

constexpr uint64_t hip_dtype_bytes(hipDataType dt) noexcept {
    switch (dt) {
        case HIP_R_8F_E4M3:
        case HIP_R_8F_E5M2:
        case HIP_R_8I:
        case HIP_R_8U:
            return 1;
        case HIP_R_16BF:
        case HIP_R_16F:
        case HIP_R_16I:
        case HIP_R_16U:
            return 2;
        case HIP_R_32F:
        case HIP_R_32I:
        case HIP_R_32U:
            return 4;
        default:
            return 0;
    }
}

enum ScaleKind : uint8_t {
    kScaleNone     = 0,
    kScaleScalar   = 1,
    kScaleOuterVec = 2,
};

Status classify_fp8_scale(const DeviceView& scale,
                          uint32_t outer_dim,
                          const char* name,
                          ScaleKind* out_kind) {
    if (!scale.valid()) {
        *out_kind = kScaleNone;
        return Status::Ok();
    }
    if (scale.size == sizeof(float)) {
        *out_kind = kScaleScalar;
        return Status::Ok();
    }
    const uint64_t vec_bytes = static_cast<uint64_t>(outer_dim) * sizeof(float);
    if (outer_dim > 1 && scale.size >= vec_bytes) {
        *out_kind = kScaleOuterVec;
        return Status::Ok();
    }
    return Status::Err(
        ErrorCode::InvalidArgument,
        std::string("HipBlasLtContext: invalid ") + name + " byte size " +
            std::to_string(scale.size) + " (expected 4 B scalar or >= " +
            std::to_string(vec_bytes) + " B outer vector)");
}

Status check_matrix_bounds(const DeviceView& v,
                           uint64_t single_elems,
                           uint64_t stride_elems,
                           uint32_t batch_count,
                           uint64_t elem_bytes,
                           const char* name) {
    if (v.dev_ptr == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string("HipBlasLtContext: null device pointer for ") + name);
    }
    uint64_t required_elems = single_elems;
    if (batch_count > 1 && stride_elems > 0) {
        required_elems = static_cast<uint64_t>(batch_count - 1) * stride_elems + single_elems;
    }
    const uint64_t required_bytes = required_elems * elem_bytes;
    if (v.size < required_bytes) {
        return Status::Err(
            ErrorCode::InvalidArgument,
            std::string("HipBlasLtContext: ") + name + " buffer too small (" +
                std::to_string(v.size) + " < " + std::to_string(required_bytes) + " B)");
    }
    return Status::Ok();
}

class HipBlasLtContextImpl final : public HipBlasLtContext {
public:
    HipBlasLtContextImpl(hipblasLtHandle_t handle,
                         DeviceBuffer&& workspace,
                         int32_t device_id) noexcept
        : handle_(handle), workspace_(std::move(workspace)), device_id_(device_id) {}

    ~HipBlasLtContextImpl() override {
        if (handle_ != nullptr) {
            ScopedHipDevice dev_guard(device_id_);
            (void)hipblasLtDestroy(handle_);
            handle_ = nullptr;
        }
        workspace_.reset();
    }

    Status gemm_bf16_to_bf16(HipStream& stream,
                             const DeviceView& a,
                             const DeviceView& b,
                             const DeviceView& c_out,
                             uint32_t m, uint32_t n, uint32_t k,
                             bool trans_a, bool trans_b,
                             float alpha, float beta) override {
        return run_gemm(stream,
                        a, /*stride_a=*/0,
                        b, /*stride_b=*/0,
                        DeviceView{}, DeviceView{},
                        c_out, /*stride_c=*/0,
                        m, n, k, /*batch_count=*/1,
                        HIP_R_16BF, HIP_R_16BF, HIP_R_16BF,
                        trans_a, trans_b, alpha, beta);
    }

    Status gemm_bf16_to_f32(HipStream& stream,
                            const DeviceView& a,
                            const DeviceView& b,
                            const DeviceView& c_out,
                            uint32_t m, uint32_t n, uint32_t k,
                            bool trans_a, bool trans_b,
                            float alpha, float beta) override {
        return run_gemm(stream,
                        a, /*stride_a=*/0,
                        b, /*stride_b=*/0,
                        DeviceView{}, DeviceView{},
                        c_out, /*stride_c=*/0,
                        m, n, k, /*batch_count=*/1,
                        HIP_R_16BF, HIP_R_16BF, HIP_R_32F,
                        trans_a, trans_b, alpha, beta);
    }

    Status gemm_fp8_to_bf16(HipStream& stream,
                            const DeviceView& a,
                            const DeviceView& b,
                            const DeviceView& scale_a,
                            const DeviceView& scale_b,
                            const DeviceView& c_out,
                            uint32_t m, uint32_t n, uint32_t k,
                            bool trans_a, bool trans_b,
                            float alpha, float beta, uint32_t ldc_elems) override {
        return run_gemm(stream,
                        a, /*stride_a=*/0,
                        b, /*stride_b=*/0,
                        scale_a, scale_b,
                        c_out, /*stride_c=*/0,
                        m, n, k, /*batch_count=*/1,
                        HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_16BF,
                        trans_a, trans_b, alpha, beta, ldc_elems);
    }

    Status gemm_fp8_to_f32(HipStream& stream,
                           const DeviceView& a,
                           const DeviceView& b,
                           const DeviceView& scale_a,
                           const DeviceView& scale_b,
                           const DeviceView& c_out,
                           uint32_t m, uint32_t n, uint32_t k,
                           bool trans_a, bool trans_b,
                           float alpha, float beta, uint32_t ldc_elems) override {
        return run_gemm(stream,
                        a, /*stride_a=*/0,
                        b, /*stride_b=*/0,
                        scale_a, scale_b,
                        c_out, /*stride_c=*/0,
                        m, n, k, /*batch_count=*/1,
                        HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_32F,
                        trans_a, trans_b, alpha, beta, ldc_elems);
    }

    Status gemm_bf16_to_bf16_strided_batched(HipStream& stream,
                                             const DeviceView& a, uint64_t stride_a_elems,
                                             const DeviceView& b, uint64_t stride_b_elems,
                                             const DeviceView& c_out, uint64_t stride_c_elems,
                                             uint32_t m, uint32_t n, uint32_t k,
                                             uint32_t batch_count,
                                             bool trans_a, bool trans_b,
                                             float alpha, float beta) override {
        return run_gemm(stream,
                        a, stride_a_elems,
                        b, stride_b_elems,
                        DeviceView{}, DeviceView{},
                        c_out, stride_c_elems,
                        m, n, k, batch_count,
                        HIP_R_16BF, HIP_R_16BF, HIP_R_16BF,
                        trans_a, trans_b, alpha, beta);
    }

    Status gemm_f16_to_f16(HipStream& stream,
                           const DeviceView& a,
                           const DeviceView& b,
                           const DeviceView& c_out,
                           uint32_t m, uint32_t n, uint32_t k,
                           bool trans_a, bool trans_b,
                           float alpha, float beta, uint32_t ldc_elems) override {
        return run_gemm(stream,
                        a, /*stride_a=*/0,
                        b, /*stride_b=*/0,
                        DeviceView{}, DeviceView{},
                        c_out, /*stride_c=*/0,
                        m, n, k, /*batch_count=*/1,
                        HIP_R_16F, HIP_R_16F, HIP_R_16F,
                        trans_a, trans_b, alpha, beta, ldc_elems);
    }

    Status gemm_f16_to_f32(HipStream& stream,
                           const DeviceView& a,
                           const DeviceView& b,
                           const DeviceView& c_out,
                           uint32_t m, uint32_t n, uint32_t k,
                           bool trans_a, bool trans_b,
                           float alpha, float beta, uint32_t ldc_elems) override {
        return run_gemm(stream,
                        a, /*stride_a=*/0,
                        b, /*stride_b=*/0,
                        DeviceView{}, DeviceView{},
                        c_out, /*stride_c=*/0,
                        m, n, k, /*batch_count=*/1,
                        HIP_R_16F, HIP_R_16F, HIP_R_32F,
                        trans_a, trans_b, alpha, beta, ldc_elems);
    }

    size_t cached_algo_count() const noexcept override {
        std::lock_guard<std::mutex> lock(cache_mu_);
        return algo_cache_.size();
    }

private:
    Status run_gemm(HipStream& stream,
                    const DeviceView& a, uint64_t stride_a_elems,
                    const DeviceView& b, uint64_t stride_b_elems,
                    const DeviceView& scale_a,
                    const DeviceView& scale_b,
                    const DeviceView& c_out, uint64_t stride_c_elems,
                    uint32_t m, uint32_t n, uint32_t k,
                    uint32_t batch_count,
                    hipDataType a_type,
                    hipDataType b_type,
                    hipDataType c_type,
                    bool trans_a,
                    bool trans_b,
                    float alpha,
                    float beta,
                    uint32_t ldc_elems = 0) {
        if (m == 0 || n == 0 || k == 0 || batch_count == 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "HipBlasLtContext: m, n, k, and batch_count must all be > 0");
        }
        auto* raw_stream = static_cast<hipStream_t>(stream.native_handle());
        if (raw_stream == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "HipBlasLtContext: invalid HipStream handle");
        }

        const uint64_t a_elem_bytes = hip_dtype_bytes(a_type);
        const uint64_t b_elem_bytes = hip_dtype_bytes(b_type);
        const uint64_t c_elem_bytes = hip_dtype_bytes(c_type);
        if (a_elem_bytes == 0 || b_elem_bytes == 0 || c_elem_bytes == 0) {
            return Status::Err(ErrorCode::InvalidArgument, "HipBlasLtContext: unsupported hipDataType");
        }

        Status st = check_matrix_bounds(a, static_cast<uint64_t>(m) * k,
                                        stride_a_elems, batch_count, a_elem_bytes, "A");
        if (!st.ok()) return st;
        st = check_matrix_bounds(b, static_cast<uint64_t>(k) * n,
                                 stride_b_elems, batch_count, b_elem_bytes, "B");
        if (!st.ok()) return st;
        const uint32_t ldc = (ldc_elems == 0) ? n : ldc_elems;
        if (ldc < n) {
            return Status::Err(ErrorCode::InvalidArgument, "HipBlasLtContext: ldc_elems must be >= n");
        }
        // Row-major C [m, n] with row stride `ldc`: last element at (m - 1) * ldc + n.
        st = check_matrix_bounds(c_out, static_cast<uint64_t>(m - 1) * ldc + n,
                                 stride_c_elems, batch_count, c_elem_bytes, "C");
        if (!st.ok()) return st;

        ScaleKind scale_a_kind = kScaleNone;
        ScaleKind scale_b_kind = kScaleNone;
        if (a_type == HIP_R_8F_E4M3 || b_type == HIP_R_8F_E4M3) {
            st = classify_fp8_scale(scale_a, m, "scale_a", &scale_a_kind);
            if (!st.ok()) return st;
            st = classify_fp8_scale(scale_b, n, "scale_b", &scale_b_kind);
            if (!st.ok()) return st;
        }

        // Build matmul descriptor (ALWAYS HIPBLAS_COMPUTE_32F + HIP_R_32F scale type).
        MatmulDescGuard matmul_desc;
        st = hipblas_status(
            hipblasLtMatmulDescCreate(&matmul_desc.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
            "hipblasLtMatmulDescCreate");
        if (!st.ok()) return st;

        // Swapped operands: hipBLASLt A = our B, hipBLASLt B = our A.
        const hipblasOperation_t op_bl_a = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        const hipblasOperation_t op_bl_b = trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        st = hipblas_status(
            hipblasLtMatmulDescSetAttribute(
                matmul_desc.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_bl_a, sizeof(op_bl_a)),
            "hipblasLtMatmulDescSetAttribute(TRANSA)");
        if (!st.ok()) return st;
        st = hipblas_status(
            hipblasLtMatmulDescSetAttribute(
                matmul_desc.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_bl_b, sizeof(op_bl_b)),
            "hipblasLtMatmulDescSetAttribute(TRANSB)");
        if (!st.ok()) return st;

        // FP8 scales follow operand swap: scale_b -> A_SCALE_*, scale_a -> B_SCALE_*.
        if (scale_b_kind != kScaleNone) {
            const void* ptr = scale_b.dev_ptr;
            st = hipblas_status(
                hipblasLtMatmulDescSetAttribute(
                    matmul_desc.desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ptr, sizeof(ptr)),
                "hipblasLtMatmulDescSetAttribute(A_SCALE_POINTER)");
            if (!st.ok()) return st;
            const hipblasLtMatmulMatrixScale_t mode =
                (scale_b_kind == kScaleOuterVec)
                    ? HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
                    : HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
            st = hipblas_status(
                hipblasLtMatmulDescSetAttribute(
                    matmul_desc.desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)),
                "hipblasLtMatmulDescSetAttribute(A_SCALE_MODE)");
            if (!st.ok()) return st;
        }
        if (scale_a_kind != kScaleNone) {
            const void* ptr = scale_a.dev_ptr;
            st = hipblas_status(
                hipblasLtMatmulDescSetAttribute(
                    matmul_desc.desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ptr, sizeof(ptr)),
                "hipblasLtMatmulDescSetAttribute(B_SCALE_POINTER)");
            if (!st.ok()) return st;
            const hipblasLtMatmulMatrixScale_t mode =
                (scale_a_kind == kScaleOuterVec)
                    ? HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
                    : HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
            st = hipblas_status(
                hipblasLtMatmulDescSetAttribute(
                    matmul_desc.desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)),
                "hipblasLtMatmulDescSetAttribute(B_SCALE_MODE)");
            if (!st.ok()) return st;
        }

        // Column-major matrix layouts for swapped operands:
        //   bl_a (our b): trans_b=false => (N, K, ld=N); trans_b=true => (K, N, ld=K)
        //   bl_b (our a): trans_a=false => (K, M, ld=K); trans_a=true => (M, K, ld=M)
        //   bl_c (our c): (N, M, ld=N)
        const uint64_t bl_a_rows = trans_b ? k : n;
        const uint64_t bl_a_cols = trans_b ? n : k;
        const int64_t  bl_a_ld   = static_cast<int64_t>(bl_a_rows);

        const uint64_t bl_b_rows = trans_a ? m : k;
        const uint64_t bl_b_cols = trans_a ? k : m;
        const int64_t  bl_b_ld   = static_cast<int64_t>(bl_b_rows);

        const uint64_t bl_c_rows = n;
        const uint64_t bl_c_cols = m;
        const int64_t  bl_c_ld   = static_cast<int64_t>(ldc);

        MatrixLayoutGuard layout_bl_a;
        MatrixLayoutGuard layout_bl_b;
        MatrixLayoutGuard layout_bl_c;

        st = hipblas_status(
            hipblasLtMatrixLayoutCreate(&layout_bl_a.layout, b_type, bl_a_rows, bl_a_cols, bl_a_ld),
            "hipblasLtMatrixLayoutCreate(bl_a)");
        if (!st.ok()) return st;
        st = hipblas_status(
            hipblasLtMatrixLayoutCreate(&layout_bl_b.layout, a_type, bl_b_rows, bl_b_cols, bl_b_ld),
            "hipblasLtMatrixLayoutCreate(bl_b)");
        if (!st.ok()) return st;
        st = hipblas_status(
            hipblasLtMatrixLayoutCreate(&layout_bl_c.layout, c_type, bl_c_rows, bl_c_cols, bl_c_ld),
            "hipblasLtMatrixLayoutCreate(bl_c)");
        if (!st.ok()) return st;

        if (batch_count > 1) {
            const int32_t bc = static_cast<int32_t>(batch_count);
            const int64_t sb_bl_a = static_cast<int64_t>(stride_b_elems);
            const int64_t sb_bl_b = static_cast<int64_t>(stride_a_elems);
            const int64_t sb_bl_c = static_cast<int64_t>(stride_c_elems);

            auto set_batch = [&](hipblasLtMatrixLayout_t lay, int64_t stride) -> Status {
                Status s1 = hipblas_status(
                    hipblasLtMatrixLayoutSetAttribute(
                        lay, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)),
                    "hipblasLtMatrixLayoutSetAttribute(BATCH_COUNT)");
                if (!s1.ok()) return s1;
                return hipblas_status(
                    hipblasLtMatrixLayoutSetAttribute(
                        lay, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)),
                    "hipblasLtMatrixLayoutSetAttribute(STRIDED_BATCH_OFFSET)");
            };

            st = set_batch(layout_bl_a.layout, sb_bl_a);
            if (!st.ok()) return st;
            st = set_batch(layout_bl_b.layout, sb_bl_b);
            if (!st.ok()) return st;
            st = set_batch(layout_bl_c.layout, sb_bl_c);
            if (!st.ok()) return st;
        }

        // Lookup or deterministically select & pin hipblasLtMatmulAlgo_t (`ROCm/rocm-libraries#12126`).
        AlgoCacheKey key{};
        key.m = m;
        key.n = n;
        key.k = k;
        key.batch_count = batch_count;
        key.stride_a_elems = (batch_count > 1) ? stride_a_elems : 0;
        key.stride_b_elems = (batch_count > 1) ? stride_b_elems : 0;
        key.stride_c_elems = (batch_count > 1) ? stride_c_elems : 0;
        key.a_type = static_cast<uint16_t>(a_type);
        key.b_type = static_cast<uint16_t>(b_type);
        key.c_type = static_cast<uint16_t>(c_type);
        key.trans_a = trans_a ? 1u : 0u;
        key.trans_b = trans_b ? 1u : 0u;
        key.scale_mode_a = static_cast<uint8_t>(scale_a_kind);
        key.scale_mode_b = static_cast<uint8_t>(scale_b_kind);
        key.beta_nonzero = (beta != 0.0f) ? 1u : 0u;
        key.ldc = ldc;

        CachedAlgo selected{};
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(cache_mu_);
            auto it = algo_cache_.find(key);
            if (it != algo_cache_.end()) {
                selected = it->second;
                found = true;
            }
        }

        if (!found) {
            PreferenceGuard pref;
            st = hipblas_status(hipblasLtMatmulPreferenceCreate(&pref.pref),
                                "hipblasLtMatmulPreferenceCreate");
            if (!st.ok()) return st;

            const uint64_t max_ws = workspace_.size();
            st = hipblas_status(
                hipblasLtMatmulPreferenceSetAttribute(
                    pref.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)),
                "hipblasLtMatmulPreferenceSetAttribute(MAX_WORKSPACE_BYTES)");
            if (!st.ok()) return st;

            constexpr int kMaxHeuristics = 8;
            hipblasLtMatmulHeuristicResult_t results[kMaxHeuristics]{};
            int returned_count = 0;
            st = hipblas_status(
                hipblasLtMatmulAlgoGetHeuristic(handle_,
                                                matmul_desc.desc,
                                                layout_bl_a.layout,
                                                layout_bl_b.layout,
                                                layout_bl_c.layout,
                                                layout_bl_c.layout,
                                                pref.pref,
                                                kMaxHeuristics,
                                                results,
                                                &returned_count),
                "hipblasLtMatmulAlgoGetHeuristic");
            if (!st.ok()) return st;

            bool picked = false;
            for (int i = 0; i < returned_count; ++i) {
                if (results[i].state == HIPBLAS_STATUS_SUCCESS &&
                    results[i].workspaceSize <= workspace_.size()) {
                    selected.algo = results[i].algo;
                    selected.workspace_size = results[i].workspaceSize;
                    picked = true;
                    break;
                }
            }
            if (!picked) {
                return Status::Err(
                    ErrorCode::Unsupported,
                    "HipBlasLtContext: no valid hipBLASLt algorithm found for M=" +
                        std::to_string(m) + " N=" + std::to_string(n) + " K=" +
                        std::to_string(k) + " batch=" + std::to_string(batch_count));
            }

            std::lock_guard<std::mutex> lock(cache_mu_);
            auto [it, inserted] = algo_cache_.emplace(key, selected);
            if (!inserted) {
                selected = it->second;
            }
        }

        void* ws_ptr = workspace_.valid() ? workspace_.dev_ptr() : nullptr;
        const size_t ws_bytes = (ws_ptr != nullptr) ? static_cast<size_t>(workspace_.size()) : 0;

        return hipblas_status(
            hipblasLtMatmul(handle_,
                            matmul_desc.desc,
                            &alpha,
                            b.dev_ptr,
                            layout_bl_a.layout,
                            a.dev_ptr,
                            layout_bl_b.layout,
                            &beta,
                            c_out.dev_ptr,
                            layout_bl_c.layout,
                            c_out.dev_ptr,
                            layout_bl_c.layout,
                            &selected.algo,
                            ws_ptr,
                            ws_bytes,
                            raw_stream),
            "hipblasLtMatmul");
    }

    hipblasLtHandle_t                                           handle_ = nullptr;
    DeviceBuffer                                                workspace_;
    int32_t                                                     device_id_ = -1;
    mutable std::mutex                                          cache_mu_;
    std::unordered_map<AlgoCacheKey, CachedAlgo, AlgoCacheKeyHash> algo_cache_;
};

} // namespace

Status create_hip_blaslt_context(HipDevice& device,
                                 uint64_t workspace_bytes,
                                 std::unique_ptr<HipBlasLtContext>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "create_hip_blaslt_context: out is null");
    }

    Status st = device.set_current();
    if (!st.ok()) {
        out->reset();
        return st;
    }

    DeviceBuffer workspace;
    if (workspace_bytes > 0) {
        st = device.alloc_device(workspace_bytes, &workspace);
        if (!st.ok()) {
            out->reset();
            return st;
        }
    }

    hipblasLtHandle_t handle = nullptr;
    st = hipblas_status(hipblasLtCreate(&handle), "hipblasLtCreate");
    if (!st.ok()) {
        out->reset();
        return st;
    }

    *out = std::make_unique<HipBlasLtContextImpl>(
        handle, std::move(workspace), device.caps().device_id);
    return Status::Ok();
}

#else

Status create_hip_blaslt_context(HipDevice& /*device*/,
                                 uint64_t /*workspace_bytes*/,
                                 std::unique_ptr<HipBlasLtContext>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "create_hip_blaslt_context: out is null");
    }
    out->reset();
    return unsupported_hip_status("create_hip_blaslt_context");
}

#endif // MAGNETO_ENABLE_HIP

} // namespace magneto::hip_detail
