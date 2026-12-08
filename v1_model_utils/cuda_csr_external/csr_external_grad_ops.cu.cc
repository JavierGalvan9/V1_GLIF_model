#if GOOGLE_CUDA
#define EIGEN_USE_GPU

#include <cuda_runtime.h>
#include <algorithm>
#include <cuda_fp16.h>
#include <type_traits>

#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"

using namespace tensorflow;
using GPUDevice = Eigen::GpuDevice;

#ifndef V1_EXTERNAL_THREADS
#define V1_EXTERNAL_THREADS 128
#endif
#ifndef V1_EXTERNAL_BATCH32_TILE
#define V1_EXTERNAL_BATCH32_TILE 4
#endif
#ifndef V1_DIRECT_CSR
#define V1_DIRECT_CSR 0
#endif

// See the recurrent operator: with direct-CSR weights the caller supplies
// `weights` and receives `weight_grad` in CSR edge order, removing the random
// `edge_ids[csr]` indirection from the inner loop.
#if V1_DIRECT_CSR
#define V1_EDGE_INDEX(csr) (csr)
#else
#define V1_EDGE_INDEX(csr) (edge_ids[csr])
#endif

// Nothing dereferences `edge_ids` under direct CSR, so the caller sends an
// empty tensor rather than one dead uint32 per edge. Requiring exactly that
// keeps the two sides from drifting: a full-length permutation arriving here
// would mean the caller still believes the kernels gather through it, and a
// short one under the gathering build would read out of bounds.
constexpr int64_t kEdgeIdsPerEdge = V1_DIRECT_CSR ? 0 : 1;

constexpr int kThreads = V1_EXTERNAL_THREADS;

#include "../cuda_csr_recurrent/event_weight_grad.cuh"

template <typename T>
__device__ __forceinline__ float4 LoadBkgFour(const T* values) {
  if constexpr (std::is_same<T, Eigen::half>::value) {
    const ::uint2 packed = *reinterpret_cast<const ::uint2*>(values);
    const float2 low =
        __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
    const float2 high =
        __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
    return make_float4(low.x, low.y, high.x, high.y);
  }
  return make_float4(values[0], values[1], values[2], values[3]);
}

template <typename T>
__device__ __forceinline__ void StoreBkgFour(T* values, float4 result) {
  if constexpr (std::is_same<T, Eigen::half>::value) {
    const __half2 low = __floats2half2_rn(result.x, result.y);
    const __half2 high = __floats2half2_rn(result.z, result.w);
    const ::uint2 packed =
        make_uint2(*reinterpret_cast<const unsigned*>(&low),
                   *reinterpret_cast<const unsigned*>(&high));
    *reinterpret_cast<::uint2*>(values) = packed;
  } else {
    values[0] = result.x;
    values[1] = result.y;
    values[2] = result.z;
    values[3] = result.w;
  }
}

// The incoming gather of a uniform kEdges-per-post CSR (the production BKG has
// four; kMaxBkgEdges bounds the instantiated counts).
constexpr int kMaxBkgEdges = 8;

template <typename T, int kEdges = 4>
__global__ void BkgGatherKernel(
    int n_pre, int n_post, const T* activity, const float* weights,
    const uint32* rows, const uint32* pre_ids, const uint32* edge_ids,
    const uint8* types, const float* basis, const T* initial, T* output) {
  const int post = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (post >= n_post) return;
  const int batch = blockIdx.y;
  const int64_t index = static_cast<int64_t>(batch) * n_post + post;
  float4 sums = initial ? LoadBkgFour(initial + index * 4)
                        : make_float4(0, 0, 0, 0);
#pragma unroll
  for (uint32 incoming = rows[post]; incoming < rows[post] + kEdges; ++incoming) {
    const float spike =
        static_cast<float>(activity[batch * n_pre + pre_ids[incoming]]);
    if (spike == 0.0f) continue;
    const float weighted = weights[edge_ids[incoming]] * spike;
    const float4 projection = LoadBkgFour(basis + types[incoming] * 4);
    sums.x += weighted * projection.x;
    sums.y += weighted * projection.y;
    sums.z += weighted * projection.z;
    sums.w += weighted * projection.w;
  }
  StoreBkgFour(output + index * 4, sums);
}

// Launches BkgGatherKernel for `n_edges / n_post` edges per post (1..kMaxBkgEdges);
// shared by the tensor and the resource operator.
template <typename T>
Status LaunchBkgGather(OpKernelContext* context, int64_t batch, int n_pre, int n_post,
                       int64_t n_edges, const T* activity, const float* weights,
                       const uint32* rows, const uint32* pre_ids, const uint32* edge_ids,
                       const uint8* types, const float* basis, const T* initial, T* output) {
  if (n_post <= 0 || n_edges % n_post != 0 || n_edges / n_post < 1 ||
      n_edges / n_post > kMaxBkgEdges) {
    return errors::InvalidArgument(
        "BKG fast path requires the same 1 to ", kMaxBkgEdges, " edges per post");
  }
  const dim3 blocks((n_post + 127) / 128, batch);
  const auto stream = context->eigen_device<GPUDevice>().stream();
#define LAUNCH_GATHER(EDGES)                                                         \
  case EDGES:                                                                        \
    return GpuLaunchKernel(BkgGatherKernel<T, EDGES>, blocks, 128, 0, stream, n_pre, \
                           n_post, activity, weights, rows, pre_ids, edge_ids,       \
                           types, basis, initial, output)
  switch (n_edges / n_post) {
    LAUNCH_GATHER(1);
    LAUNCH_GATHER(2);
    LAUNCH_GATHER(3);
    LAUNCH_GATHER(5);
    LAUNCH_GATHER(6);
    LAUNCH_GATHER(7);
    LAUNCH_GATHER(8);
    default: LAUNCH_GATHER(4);
  }
#undef LAUNCH_GATHER
}

template <typename T>
class BkgCsrForwardOp : public OpKernel {
 public:
  explicit BkgCsrForwardOp(OpKernelConstruction* context) : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("n_post", &n_post_));
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& activity = context->input(0);
    const Tensor& weights = context->input(1);
    const Tensor& rows = context->input(2);
    const Tensor& pre_ids = context->input(3);
    const Tensor& edge_ids = context->input(4);
    const Tensor& types = context->input(5);
    const Tensor& basis = context->input(6);
    const Tensor& initial = context->input(7);
    OP_REQUIRES(context, activity.dims() == 2,
                errors::InvalidArgument("activity must be rank two"));
    OP_REQUIRES(context, basis.dims() == 2 && basis.dim_size(1) == 4,
                errors::InvalidArgument("basis must have four columns"));
    OP_REQUIRES(context, rows.NumElements() == n_post_ + 1,
                errors::InvalidArgument(
                    "incoming_row_splits must have n_post + 1 entries"));
    OP_REQUIRES(context,
                pre_ids.NumElements() == edge_ids.NumElements() &&
                    types.NumElements() == edge_ids.NumElements(),
                errors::InvalidArgument("incoming CSR arrays must have equal lengths"));
    const int64_t count = activity.dim_size(0) * n_post_;
    const TensorShape shape({count, 4});
    OP_REQUIRES(context,
                initial.NumElements() == 0 || initial.shape() == shape,
                errors::InvalidArgument("initial must be empty or match output"));
    Tensor* output;
    OP_REQUIRES_OK(context, context->forward_input_or_allocate_output(
                                {7}, 0, shape, &output));
    if (count == 0) return;
    OP_REQUIRES_OK(context, LaunchBkgGather<T>(
                                context, activity.dim_size(0),
                                static_cast<int>(activity.dim_size(1)), n_post_,
                                edge_ids.NumElements(), activity.flat<T>().data(),
                                weights.flat<float>().data(),
                                rows.flat<uint32>().data(),
                                pre_ids.flat<uint32>().data(),
                                edge_ids.flat<uint32>().data(),
                                types.flat<uint8>().data(), basis.flat<float>().data(),
                                initial.NumElements() ? initial.flat<T>().data()
                                                      : nullptr,
                                output->flat<T>().data()));
  }

 private:
  int n_post_;
};

template <typename T>
constexpr int LaunchThreads() {
  return std::is_same<T, Eigen::half>::value ? kThreads : 256;
}

template <typename T>
__device__ __forceinline__ float AsFloat(T value) {
  return static_cast<float>(value);
}

template <typename T, int kBasis>
struct BasisProjection {
  __device__ __forceinline__ static float Apply(
      const T* upstream, const float* basis, int type, int n_basis) {
    float result = 0.0f;
#pragma unroll
    for (int receptor = 0; receptor < kBasis; ++receptor) {
      result += AsFloat(upstream[receptor]) *
                AsFloat(basis[type * kBasis + receptor]);
    }
    return result;
  }
};

template <typename T>
struct BasisProjection<T, 0> {
  __device__ __forceinline__ static float Apply(
      const T* upstream, const float* basis, int type, int n_basis) {
    float result = 0.0f;
    for (int receptor = 0; receptor < n_basis; ++receptor) {
      result += AsFloat(upstream[receptor]) *
                AsFloat(basis[type * n_basis + receptor]);
    }
    return result;
  }
};

// The batch tile of the weight gradient's direct path: the whole batch at 1,
// 2, 4, 8 and 16, V1_EXTERNAL_BATCH32_TILE at 32, 32 at 64, 128, 256 (and 512
// with at least 1,024 non-empty rows), four otherwise. These are the tiles of
// the atomic kernels this path replaced, so it adds the same tile sums.
__host__ __forceinline__ int DirectWeightTile(int64_t batch, int64_t n_rows) {
  switch (batch) {
    case 1: case 2: case 4: case 8: case 16: return static_cast<int>(batch);
    case 32: return V1_EXTERNAL_BATCH32_TILE;
    case 64: case 128: case 256: return 32;
    case 512: return n_rows >= 1024 ? 32 : 4;
    default: return 4;
  }
}

// Direct weight gradient (every dtype and basis width; the FP32 dense path):
// per edge, each tile of kTile consecutive samples is summed in sample order,
// then the tiles in tile order onto zero, skipping zero tiles (one tile: stored
// as is). That is the order in which the atomic kernels it replaced usually
// landed their tile sums (launch order, tile-major) and the only order where
// they were deterministic, so it reproduces them bit for bit there, now
// deterministically everywhere. One launch covers the kDirectSpan samples from
// `first` (whole tiles; `kGuard` only for the last, partial span) and adds
// onto what the previous launch stored, so each launch reads only a slice of
// `current_grad` (L2-resident at production sizes) the way the tile blocks of
// the atomic kernels did. `blockIdx.y` splits a row into contiguous chunks so
// that BKG's 100 rows fill the GPU.
constexpr int kDirectSpan = 32;

template <typename T, int kBasis, int kTile, bool kGuard>
__device__ __forceinline__ void WeightBackwardDirect(
    int64_t batch_size, int first, int64_t n_pre, int n_post, int n_basis,
    const T* activity, const T* current_grad, const uint32* post_ids,
    const uint8* synapse_types, const uint32* row_splits, const uint32* edge_ids,
    const uint32* nonempty_rows, int64_t n_rows, uint32 splits, const float* basis,
    float* weight_grad) {
  static_assert(kDirectSpan % kTile == 0, "a span holds whole tiles");
  const int64_t row_id = blockIdx.x;
  if (row_id >= n_rows) return;
  const uint32 pre = nonempty_rows[row_id];
  const uint32 row_start = row_splits[pre];
  const uint32 row_end = row_splits[pre + 1];
  const uint32 chunk = (row_end - row_start + splits - 1) / splits;
  const uint32 start = row_start + blockIdx.y * chunk;
  const uint32 end = min(row_end, start + chunk);
  for (uint32 csr = start + threadIdx.x; csr < end; csr += blockDim.x) {
    const uint32 edge = V1_EDGE_INDEX(csr);
    const uint32 post = post_ids[csr];
    const uint32 type = synapse_types[csr];
    // One tile's sum, guarded only for a partial tile: unguarded, all of its
    // loads can be issued ahead of the sum.
    const auto tile_sum = [&](int tile_first, auto guard) {
      float tile_weight_grad = 0.0f;
#pragma unroll
      for (int offset = 0; offset < kTile; ++offset) {
        const int batch = tile_first + offset;
        if (!decltype(guard)::value || batch < batch_size) {
          const T* upstream =
              current_grad + (batch * static_cast<int64_t>(n_post) + post) * n_basis;
          tile_weight_grad +=
              BasisProjection<T, kBasis>::Apply(upstream, basis, type, n_basis) *
              AsFloat(activity[batch * n_pre + pre]);
        }
      }
      return tile_weight_grad;
    };
    float total = first == 0 ? 0.0f : weight_grad[edge];
#pragma unroll
    for (int tile = 0; tile < kDirectSpan; tile += kTile) {
      if (kGuard && first + tile >= batch_size) break;
      const float tile_weight_grad =
          !kGuard || first + tile + kTile <= batch_size
              ? tile_sum(first + tile, std::false_type())
              : tile_sum(first + tile, std::true_type());
      if (batch_size <= kTile) {
        total = tile_weight_grad;
      } else if (tile_weight_grad != 0.0f) {
        total += tile_weight_grad;
      }
    }
    weight_grad[edge] = total;
  }
}

// The entry points of WeightBackwardDirect, one per launch width. FP16 blocks
// have kThreads threads, so its bound holds every variant to the registers such
// a block allows: unbounded, ptxas gave some variants up to 239 per thread
// (which ones depends on the target architecture) and their launches were
// refused. FP32 blocks have 256 threads, which fit any allocation, and stay
// unbounded so their code is unchanged: a bound of 256 reallocates registers
// (40 to 112 in some variants) and moves FP32 timings both ways.
template <typename T, int kBasis, int kTile, bool kGuard>
__global__ void WeightBackwardDirectKernel(
    int64_t batch_size, int first, int64_t n_pre, int n_post, int n_basis,
    const T* activity, const T* current_grad, const uint32* post_ids,
    const uint8* synapse_types, const uint32* row_splits, const uint32* edge_ids,
    const uint32* nonempty_rows, int64_t n_rows, uint32 splits, const float* basis,
    float* weight_grad) {
  WeightBackwardDirect<T, kBasis, kTile, kGuard>(
      batch_size, first, n_pre, n_post, n_basis, activity, current_grad, post_ids,
      synapse_types, row_splits, edge_ids, nonempty_rows, n_rows, splits, basis,
      weight_grad);
}

template <int kBasis, int kTile, bool kGuard>
__global__ __launch_bounds__(kThreads) void WeightBackwardDirectHalfKernel(
    int64_t batch_size, int first, int64_t n_pre, int n_post, int n_basis,
    const Eigen::half* activity, const Eigen::half* current_grad,
    const uint32* post_ids, const uint8* synapse_types, const uint32* row_splits,
    const uint32* edge_ids, const uint32* nonempty_rows, int64_t n_rows,
    uint32 splits, const float* basis, float* weight_grad) {
  WeightBackwardDirect<Eigen::half, kBasis, kTile, kGuard>(
      batch_size, first, n_pre, n_post, n_basis, activity, current_grad, post_ids,
      synapse_types, row_splits, edge_ids, nonempty_rows, n_rows, splits, basis,
      weight_grad);
}

template <typename T, int kBasis, int kTile, bool kGuard>
constexpr auto DirectWeightKernel() {
  if constexpr (std::is_same<T, Eigen::half>::value) {
    return WeightBackwardDirectHalfKernel<kBasis, kTile, kGuard>;
  } else {
    return WeightBackwardDirectKernel<T, kBasis, kTile, kGuard>;
  }
}

// ---------------------------------------------------------------------------
// Packed batch-lane rewrite of the external (LGN/BKG) gradient kernels.
//
// These mirror the recurrent operator's promoted design. Giving a lane `kPack`
// consecutive FP32 batch samples shrinks an edge from 32 lanes to 32 / kPack,
// so a warp splits into that many independent edge slots and one 16-byte load
// serves all of them. Nothing about the arithmetic changes: the projection
// stays FP32 and both reductions stay FP32.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32 ExtLoadIndex(const uint32* address) {
  return __ldcs(address);
}

__device__ __forceinline__ float ExtLoadWeight(const float* address) {
  return __ldcs(address);
}

__device__ __forceinline__ void ExtStoreGrad(float* address, float value) {
  __stcs(address, value);
}

template <int kHalf, int kMask>
__device__ __forceinline__ void ExtButterflyReduce(float* partial, int lane) {
  const bool upper = (lane & kMask) != 0;
#pragma unroll
  for (int index = 0; index < kHalf; ++index) {
    const float keep = upper ? partial[kHalf + index] : partial[index];
    const float send = upper ? partial[index] : partial[kHalf + index];
    partial[index] = keep + __shfl_xor_sync(0xffffffff, send, kMask);
  }
  if constexpr (kHalf > 1) ExtButterflyReduce<kHalf / 2, kMask * 2>(partial, lane);
}

template <int kBits>
__device__ __forceinline__ int ExtReverseBits(int value) {
  int result = 0;
#pragma unroll
  for (int bit = 0; bit < kBits; ++bit) {
    result |= ((value >> bit) & 1) << (kBits - 1 - bit);
  }
  return result;
}

template <int kPack>
struct ExtPackedProjection {
  __device__ __forceinline__ static void Load(const float* source, float* out);
};

template <>
struct ExtPackedProjection<1> {
  __device__ __forceinline__ static void Load(const float* source, float* out) {
    out[0] = *source;
  }
};

template <>
struct ExtPackedProjection<2> {
  __device__ __forceinline__ static void Load(const float* source, float* out) {
    const ::float2 raw = *reinterpret_cast<const ::float2*>(source);
    out[0] = raw.x; out[1] = raw.y;
  }
};

template <>
struct ExtPackedProjection<4> {
  __device__ __forceinline__ static void Load(const float* source, float* out) {
    const ::float4 raw = *reinterpret_cast<const ::float4*>(source);
    out[0] = raw.x;
    out[1] = raw.y;
    out[2] = raw.z;
    out[3] = raw.w;
  }
};

// Compact projection with a shared-memory transpose. The pair-major output the
// row kernels want makes the direct mapping give consecutive threads
// consecutive batch samples of one pair, whose current gradients are
// `n_post * n_basis` apart; each lane then pulls its own 32-byte sector for the
// 8 bytes it needs. Reading pair-contiguous and writing batch-contiguous
// coalesces both halves.
// One CSR row per block leaves most of the GPU idle when a population has few
// presynaptic sources: BKG has 100 rows against a 4,512-block resident
// capacity. Splitting each row across `blockIdx.y` restores it. LGN's 17,400
// rows already exceed the capacity, so it gets one split and is unaffected.
__host__ __forceinline__ uint32 RowSplitCount(int64_t n_rows) {
  constexpr int64_t kTargetBlocks = 4512;
  if (n_rows <= 0) return 1;
  const int64_t splits = (kTargetBlocks + n_rows - 1) / n_rows;
  return static_cast<uint32>(std::min<int64_t>(64, std::max<int64_t>(1, splits)));
}

template <typename T, int kBasis, int kBatch, int kPairsPerTile>
__global__ void ProjectCompactTiledKernel(
    int n_post, int n_basis, int64_t n_pairs, const uint32* pair_posts,
    const uint8* pair_types, const T* current_grad, const float* basis,
    float* projected) {
  constexpr int kTileElements = kPairsPerTile * kBatch;
  __shared__ float tile[kBatch][kPairsPerTile + 2];
  const int64_t pair_base = static_cast<int64_t>(blockIdx.x) * kPairsPerTile;
  for (int index = threadIdx.x; index < kTileElements; index += blockDim.x) {
    const int column = index % kPairsPerTile;
    const int batch = index / kPairsPerTile;
    const int64_t pair = pair_base + column;
    float value = 0.0f;
    if (pair < n_pairs) {
      value = BasisProjection<T, kBasis>::Apply(
          current_grad + (static_cast<int64_t>(batch) * n_post +
                          pair_posts[pair]) * n_basis,
          basis, pair_types[pair], n_basis);
    }
    tile[batch][column] = value;
  }
  __syncthreads();
  for (int index = threadIdx.x; index < kTileElements; index += blockDim.x) {
    const int batch = index % kBatch;
    const int column = index / kBatch;
    const int64_t pair = pair_base + column;
    if (pair < n_pairs) projected[pair * kBatch + batch] = tile[batch][column];
  }
}

// Weight gradient. `blockIdx.y` splits one CSR row across several blocks, which
// the BKG population needs: it has 100 rows of about 8,150 edges each, so the
// row-per-block decomposition fills 2% of a GPU that holds 4,512 blocks. Splits
// are aligned to the `kWarps * kTile` granularity so a split boundary never
// adds tail waste beyond the row's own.
template <typename T, int kBatch, int kPack, int kWarps, int kTile>
__global__ __launch_bounds__(32 * kWarps) void WeightBackwardPackedKernel(
    int64_t n_pre, const T* activity, const float* projected,
    const uint32* pair_ids, const uint32* edge_ids, const uint32* row_splits,
    const uint32* nonempty_rows, int64_t n_rows, uint32 splits,
    float* weight_grad) {
  constexpr int kLanesPerEdge = kBatch / kPack;
  constexpr int kSlots = 32 / kLanesPerEdge;
  constexpr int kPerSlot = kTile / kSlots;
  constexpr int kIndexBits = kPerSlot == 8 ? 3 : (kPerSlot == 4 ? 2 : 1);
  constexpr uint32 kGrain = kWarps * kTile;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int slot = lane / kLanesPerEdge;
  const int sub = lane % kLanesPerEdge;
  const int64_t row_id = blockIdx.x;
  if (row_id >= n_rows) return;

  const uint32 pre = nonempty_rows[row_id];
  const uint32 row_start = row_splits[pre];
  const uint32 row_end = row_splits[pre + 1];
  const uint32 chunks = (row_end - row_start + kGrain - 1) / kGrain;
  const uint32 chunks_per_split = (chunks + splits - 1) / splits;
  const uint32 start = row_start + blockIdx.y * chunks_per_split * kGrain;
  if (start >= row_end) return;
  const uint32 end = min(row_end, start + chunks_per_split * kGrain);

  float sample[kPack];
#pragma unroll
  for (int index = 0; index < kPack; ++index) {
    sample[index] = AsFloat(
        activity[static_cast<int64_t>(sub * kPack + index) * n_pre + pre]);
  }
  const int target = ExtReverseBits<kIndexBits>(sub & (kPerSlot - 1));

  for (uint32 base = start + warp * kTile; base < end; base += kGrain) {
    const uint32 edge_lane = base + lane;
    const bool own = lane < kTile && edge_lane < end;
    const uint32 my_pair = own ? ExtLoadIndex(pair_ids + edge_lane) : 0u;
    float partial[kPerSlot];
#pragma unroll
    for (int step = 0; step < kPerSlot; ++step) {
      const int column = kSlots * step + slot;
      const uint32 pair = __shfl_sync(0xffffffff, my_pair, column);
      float value[kPack];
      if (base + column < end) {
        ExtPackedProjection<kPack>::Load(
            projected + static_cast<int64_t>(pair) * kBatch + sub * kPack, value);
      } else {
#pragma unroll
        for (int index = 0; index < kPack; ++index) value[index] = 0.0f;
      }
      float sum = 0.0f;
#pragma unroll
      for (int index = 0; index < kPack; ++index) sum += value[index] * sample[index];
      partial[step] = sum;
    }
    if constexpr (kPerSlot > 1) ExtButterflyReduce<kPerSlot / 2, 1>(partial, lane);
#pragma unroll
    for (int mask = kPerSlot; mask < kLanesPerEdge; mask <<= 1) {
      partial[0] += __shfl_xor_sync(0xffffffff, partial[0], mask);
    }
    const uint32 edge = base + kSlots * target + slot;
    if (sub < kPerSlot && edge < end) {
      ExtStoreGrad(weight_grad + V1_EDGE_INDEX(edge), partial[0]);
    }
  }
}

// Activity gradient. The batch-lane mapping removes the reduction rather than
// replacing it: each lane owns `kPack` batch samples and accumulates the whole
// row itself, so there is no block-wide tree and no 8 KiB scratch. It also
// covers all 32 samples in one pass, where the tiled form re-read every edge's
// `weights` and `pair_ids` once per eight-sample tile.
// `splits` divides a row across `blockIdx.y`, for populations whose row count
// alone cannot fill the GPU: BKG has 100 rows against a 4,512-block capacity.
// Split blocks cannot each own the output, so they accumulate into a float
// scratch that `CastActivityGradKernel` then narrows; with `splits == 1` the
// scratch is skipped and the block writes the output directly.
template <typename T, int kBatch, int kPack, int kWarps, int kTile>
__global__ __launch_bounds__(32 * kWarps) void ActivityBackwardPackedKernel(
    int64_t n_pre, const float* projected, const float* weights,
    const uint32* pair_ids, const uint32* edge_ids, const uint32* row_splits,
    const uint32* nonempty_rows, int64_t n_rows, uint32 splits, float* scratch,
    T* activity_grad) {
  constexpr int kLanesPerEdge = kBatch / kPack;
  constexpr int kSlots = 32 / kLanesPerEdge;
  constexpr int kPerSlot = kTile / kSlots;
  constexpr uint32 kGrain = kWarps * kTile;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int slot = lane / kLanesPerEdge;
  const int sub = lane % kLanesPerEdge;
  const int64_t row_id = blockIdx.x;
  if (row_id >= n_rows) return;

  __shared__ float partials[kWarps][32];

  const uint32 pre = nonempty_rows[row_id];
  const uint32 row_start = row_splits[pre];
  const uint32 row_end = row_splits[pre + 1];
  const uint32 chunks = (row_end - row_start + kGrain - 1) / kGrain;
  const uint32 chunks_per_split = (chunks + splits - 1) / splits;
  const uint32 start = row_start + blockIdx.y * chunks_per_split * kGrain;
  if (start >= row_end) return;
  const uint32 end = min(row_end, start + chunks_per_split * kGrain);
  float grad[kPack];
#pragma unroll
  for (int index = 0; index < kPack; ++index) grad[index] = 0.0f;

  for (uint32 base = start + warp * kTile; base < end; base += kWarps * kTile) {
    const uint32 edge_lane = base + lane;
    const bool own = lane < kTile && edge_lane < end;
    const uint32 my_pair = own ? ExtLoadIndex(pair_ids + edge_lane) : 0u;
    const float my_weight =
        own ? ExtLoadWeight(weights + V1_EDGE_INDEX(edge_lane)) : 0.0f;
#pragma unroll
    for (int step = 0; step < kPerSlot; ++step) {
      const int column = kSlots * step + slot;
      const uint32 pair = __shfl_sync(0xffffffff, my_pair, column);
      const float weight = __shfl_sync(0xffffffff, my_weight, column);
      if (base + column < end) {
        float value[kPack];
        ExtPackedProjection<kPack>::Load(
            projected + static_cast<int64_t>(pair) * kBatch + sub * kPack, value);
#pragma unroll
        for (int index = 0; index < kPack; ++index) {
          grad[index] += value[index] * weight;
        }
      }
    }
  }

  // Every slot accumulated the same batch samples from a different edge subset.
#pragma unroll
  for (int mask = kLanesPerEdge; mask < 32; mask <<= 1) {
#pragma unroll
    for (int index = 0; index < kPack; ++index) {
      grad[index] += __shfl_xor_sync(0xffffffff, grad[index], mask);
    }
  }
  if (lane < kLanesPerEdge) {
#pragma unroll
    for (int index = 0; index < kPack; ++index) {
      partials[warp][sub * kPack + index] = grad[index];
    }
  }
  __syncthreads();
  if (warp == 0 && lane < kBatch) {
    float total = 0.0f;
#pragma unroll
    for (int source = 0; source < kWarps; ++source) total += partials[source][lane];
    const int64_t offset = static_cast<int64_t>(lane) * n_pre + pre;
    if (scratch != nullptr) {
      atomicAdd(scratch + offset, total);
    } else {
      activity_grad[offset] = static_cast<T>(total);
    }
  }
}

template <typename T>
__global__ void CastActivityGradKernel(int64_t elements, const float* scratch,
                                       T* activity_grad) {
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    activity_grad[index] = static_cast<T>(scratch[index]);
  }
}

template <typename T, int kBasis, int kTile>
__global__ void ActivityBackwardKernel(
    int64_t batch_size, int64_t n_pre, int n_post, int n_basis,
    const T* current_grad, const float* weights, const uint32* post_ids,
    const uint8* synapse_types, const uint32* row_splits,
    const uint32* edge_ids, const uint32* nonempty_rows, int64_t n_rows,
    const float* basis, T* activity_grad) {
  __shared__ float partial[kTile][256];
  const int64_t tile_id = blockIdx.x / n_rows;
  const int64_t row_id = blockIdx.x - tile_id * n_rows;
  if (row_id >= n_rows) return;
  const int64_t first_batch = tile_id * kTile;
  const uint32 pre = nonempty_rows[row_id];
  float local[kTile] = {};
  for (uint32 csr = row_splits[pre] + threadIdx.x;
       csr < row_splits[pre + 1]; csr += blockDim.x) {
    const uint32 edge = V1_EDGE_INDEX(csr);
#pragma unroll
    for (int offset = 0; offset < kTile; ++offset) {
      const int64_t batch = first_batch + offset;
      if (batch < batch_size) {
        local[offset] += weights[edge] * BasisProjection<T, kBasis>::Apply(
            current_grad +
                (batch * static_cast<int64_t>(n_post) + post_ids[csr]) *
                    n_basis,
            basis, synapse_types[csr], n_basis);
      }
    }
  }
#pragma unroll
  for (int offset = 0; offset < kTile; ++offset) {
    partial[offset][threadIdx.x] = local[offset];
  }
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int offset = 0; offset < kTile; ++offset) {
        partial[offset][threadIdx.x] += partial[offset][threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
#pragma unroll
    for (int offset = 0; offset < kTile; ++offset) {
      const int64_t batch = first_batch + offset;
      if (batch < batch_size) {
        activity_grad[batch * n_pre + pre] =
            static_cast<T>(partial[offset][0]);
      }
    }
  }
}

template <typename T, int kBasis, int kBatch, int kPairsPerTile>
__global__ void ProjectCompactBatchTilesKernel(
    int n_post, int n_basis, int64_t n_pairs, const uint32* pair_posts,
    const uint8* pair_types, const T* current_grad, const float* basis,
    float* projected) {
  constexpr int kBatchTile = 32;
  constexpr int kElements = kPairsPerTile * kBatchTile;
  __shared__ float tile[kBatchTile][kPairsPerTile + 2];
  const int64_t pair_base = static_cast<int64_t>(blockIdx.x) * kPairsPerTile;
  const int batch_base = blockIdx.y * kBatchTile;
  for (int i = threadIdx.x; i < kElements; i += blockDim.x) {
    const int column = i % kPairsPerTile;
    const int local_batch = i / kPairsPerTile;
    const int64_t pair = pair_base + column;
    float value = 0.0f;
    if (pair < n_pairs) {
      value = BasisProjection<T, kBasis>::Apply(
          current_grad +
              (static_cast<int64_t>(batch_base + local_batch) * n_post +
               pair_posts[pair]) * n_basis,
          basis, pair_types[pair], n_basis);
    }
    tile[local_batch][column] = value;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kElements; i += blockDim.x) {
    const int local_batch = i % kBatchTile;
    const int column = i / kBatchTile;
    const int64_t pair = pair_base + column;
    if (pair < n_pairs) {
      projected[pair * static_cast<int64_t>(kBatch) + batch_base + local_batch] =
          tile[local_batch][column];
    }
  }
}

template <typename T, int kBatch, int kWarps, int kTile>
__global__ __launch_bounds__(32 * kWarps) void WeightBackwardPackedLargeKernel(
    int64_t n_pre, const T* activity, const float* projected,
    const uint32* pair_ids, const uint32* edge_ids, const uint32* row_splits,
    const uint32* nonempty_rows, int64_t n_rows, uint32 splits,
    float* weight_grad) {
  constexpr int kPack = 4;
  constexpr int kLanesPerEdge = 8;
  constexpr int kSlots = 4;
  constexpr int kPerSlot = kTile / kSlots;
  constexpr int kIndexBits = kPerSlot == 8 ? 3 : (kPerSlot == 4 ? 2 : 1);
  constexpr uint32 kGrain = kWarps * kTile;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int slot = lane / kLanesPerEdge;
  const int sub = lane % kLanesPerEdge;
  const int64_t row_id = blockIdx.x;
  if (row_id >= n_rows) return;
  const uint32 pre = nonempty_rows[row_id];
  const uint32 row_start = row_splits[pre];
  const uint32 row_end = row_splits[pre + 1];
  const uint32 chunks = (row_end - row_start + kGrain - 1) / kGrain;
  const uint32 chunks_per_split = (chunks + splits - 1) / splits;
  const uint32 start = row_start + blockIdx.y * chunks_per_split * kGrain;
  if (start >= row_end) return;
  const uint32 end = min(row_end, start + chunks_per_split * kGrain);
  const int target = ExtReverseBits<kIndexBits>(sub & (kPerSlot - 1));
  for (uint32 base = start + warp * kTile; base < end; base += kGrain) {
    const uint32 edge_lane = base + lane;
    const bool own = edge_lane < end;
    const uint32 my_pair = own ? ExtLoadIndex(pair_ids + edge_lane) : 0u;
    float partial[kPerSlot] = {};
#pragma unroll
    for (int batch_tile = 0; batch_tile < kBatch / 32; ++batch_tile) {
      float sample[kPack];
#pragma unroll
      for (int i = 0; i < kPack; ++i) {
        const int batch = batch_tile * 32 + sub * kPack + i;
        sample[i] = AsFloat(activity[static_cast<int64_t>(batch) * n_pre + pre]);
      }
#pragma unroll
      for (int step = 0; step < kPerSlot; ++step) {
        const int column = kSlots * step + slot;
        const uint32 pair = __shfl_sync(0xffffffff, my_pair, column);
        if (base + column < end) {
          float value[kPack];
          ExtPackedProjection<kPack>::Load(
              projected + static_cast<int64_t>(pair) * kBatch +
                  batch_tile * 32 + sub * kPack,
              value);
#pragma unroll
          for (int i = 0; i < kPack; ++i) partial[step] += value[i] * sample[i];
        }
      }
    }
    if constexpr (kPerSlot > 1) ExtButterflyReduce<kPerSlot / 2, 1>(partial, lane);
#pragma unroll
    for (int mask = kPerSlot; mask < kLanesPerEdge; mask <<= 1) {
      partial[0] += __shfl_xor_sync(0xffffffff, partial[0], mask);
    }
    const uint32 edge = base + kSlots * target + slot;
    if (sub < kPerSlot && edge < end) {
      ExtStoreGrad(weight_grad + V1_EDGE_INDEX(edge), partial[0]);
    }
  }
}

template <typename T, int kBatch, int kWarps, int kTile>
__global__ __launch_bounds__(32 * kWarps) void ActivityBackwardPackedLargeKernel(
    int64_t n_pre, const float* projected, const float* weights,
    const uint32* pair_ids, const uint32* edge_ids, const uint32* row_splits,
    const uint32* nonempty_rows, int64_t n_rows, uint32 splits, float* scratch,
    T* activity_grad) {
  constexpr int kPack = 4;
  constexpr int kLanesPerEdge = 8;
  constexpr int kSlots = 4;
  constexpr int kPerSlot = kTile / kSlots;
  constexpr uint32 kGrain = kWarps * kTile;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int slot = lane / kLanesPerEdge;
  const int sub = lane % kLanesPerEdge;
  const int64_t row_id = blockIdx.x;
  if (row_id >= n_rows) return;
  __shared__ float partials[kWarps][32];
  const uint32 pre = nonempty_rows[row_id];
  const uint32 row_start = row_splits[pre];
  const uint32 row_end = row_splits[pre + 1];
  const uint32 chunks = (row_end - row_start + kGrain - 1) / kGrain;
  const uint32 chunks_per_split = (chunks + splits - 1) / splits;
  const uint32 start = row_start + blockIdx.y * chunks_per_split * kGrain;
  if (start >= row_end) return;
  const uint32 end = min(row_end, start + chunks_per_split * kGrain);
  const int batch_base = blockIdx.z * 32;
  float grad[kPack] = {};
  for (uint32 base = start + warp * kTile; base < end; base += kGrain) {
    const uint32 edge_lane = base + lane;
    const bool own = edge_lane < end;
    const uint32 my_pair = own ? ExtLoadIndex(pair_ids + edge_lane) : 0u;
    const float my_weight =
        own ? ExtLoadWeight(weights + V1_EDGE_INDEX(edge_lane)) : 0.0f;
#pragma unroll
    for (int step = 0; step < kPerSlot; ++step) {
      const int column = kSlots * step + slot;
      const uint32 pair = __shfl_sync(0xffffffff, my_pair, column);
      const float weight = __shfl_sync(0xffffffff, my_weight, column);
      if (base + column < end) {
        float value[kPack];
        ExtPackedProjection<kPack>::Load(
            projected + static_cast<int64_t>(pair) * kBatch + batch_base +
                sub * kPack,
            value);
#pragma unroll
        for (int i = 0; i < kPack; ++i) grad[i] += value[i] * weight;
      }
    }
  }
#pragma unroll
  for (int mask = kLanesPerEdge; mask < 32; mask <<= 1) {
#pragma unroll
    for (int i = 0; i < kPack; ++i) grad[i] += __shfl_xor_sync(0xffffffff, grad[i], mask);
  }
  if (lane < kLanesPerEdge) {
#pragma unroll
    for (int i = 0; i < kPack; ++i) partials[warp][sub * kPack + i] = grad[i];
  }
  __syncthreads();
  if (warp == 0) {
    float total = 0.0f;
#pragma unroll
    for (int source = 0; source < kWarps; ++source) total += partials[source][lane];
    const int64_t offset = static_cast<int64_t>(batch_base + lane) * n_pre + pre;
    if (scratch != nullptr) atomicAdd(scratch + offset, total);
    else activity_grad[offset] = static_cast<T>(total);
  }
}

#include "generic_backward_kernels.cuh"

template <typename T, int kBasis>
Status LaunchWeightBackward(
    OpKernelContext* context, const Tensor& activity,
    const Tensor& current_grad, const Tensor& post_ids,
    const Tensor& synapse_types, const Tensor& row_splits,
    const Tensor& edge_ids, const Tensor& nonempty_rows, const Tensor& basis,
    const Tensor& pair_ids, const Tensor& pair_posts, const Tensor& pair_types,
    int n_post, Tensor* weight_grad) {
  const int64_t n_rows = nonempty_rows.NumElements();
  const int64_t batch = activity.dim_size(0);
  auto device = context->eigen_device<GPUDevice>();
  // Every path below writes each CSR position exactly once (row splits
  // partition every non-empty row, and every edge is in one), so only an empty
  // problem needs the output cleared.
  if (batch == 0 || n_rows == 0) {
    cudaMemsetAsync(weight_grad->flat<float>().data(), 0,
                    weight_grad->NumElements() * sizeof(float), device.stream());
    return OkStatus();
  }
  const int n_basis = basis.dim_size(1);
  // The compact paths serve FP16; FP32 keeps the direct kernel's order.
  constexpr bool kCompact = std::is_same<T, Eigen::half>::value;
  if (kCompact && kBasis == 4 && pair_posts.NumElements() > 0 && batch <= 32 &&
      (batch & (batch - 1)) == 0) {
#define LAUNCH_COMPACT_WEIGHT(BATCH, PACK) do {                                Tensor projected_tensor;                                                   const int64_t projected_elements = pair_posts.NumElements() * BATCH;       TF_RETURN_IF_ERROR(context->allocate_temp(                                      DT_FLOAT, TensorShape({projected_elements}), &projected_tensor));       constexpr int kPairsPerTile = 32;                                          TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             ProjectCompactTiledKernel<T, kBasis, BATCH, kPairsPerTile>,                 static_cast<int>((pair_posts.NumElements() + kPairsPerTile - 1) /                            kPairsPerTile),                                            256, 0, device.stream(), n_post, n_basis, pair_posts.NumElements(),         pair_posts.flat<uint32>().data(), pair_types.flat<uint8>().data(),          current_grad.flat<T>().data(), basis.flat<float>().data(),                      projected_tensor.flat<float>().data()));                                constexpr int kWarps = 2;                                                  constexpr int kTile = 32;                                                  const uint32 splits = RowSplitCount(n_rows);                                TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             WeightBackwardPackedKernel<T, BATCH, PACK, kWarps, kTile>,                  dim3(static_cast<unsigned>(n_rows), splits), 32 * kWarps, 0,                 device.stream(), activity.dim_size(1), activity.flat<T>().data(),           projected_tensor.flat<float>().data(), pair_ids.flat<uint32>().data(),         edge_ids.flat<uint32>().data(), row_splits.flat<uint32>().data(),           nonempty_rows.flat<uint32>().data(), n_rows, splits,                        weight_grad->flat<float>().data()));                                    return OkStatus();                                                        } while (false)
    switch (batch) {
      case 1: LAUNCH_COMPACT_WEIGHT(1, 1);
      case 2: LAUNCH_COMPACT_WEIGHT(2, 2);
      case 4: LAUNCH_COMPACT_WEIGHT(4, 4);
      case 8: LAUNCH_COMPACT_WEIGHT(8, 4);
      case 16: LAUNCH_COMPACT_WEIGHT(16, 4);
      case 32: LAUNCH_COMPACT_WEIGHT(32, 4);
    }
#undef LAUNCH_COMPACT_WEIGHT
  }
#define LAUNCH_COMPACT_WEIGHT_LARGE(BATCH) do {                                Tensor projected_tensor;                                                   const int64_t n_pairs = pair_posts.NumElements();                          TF_RETURN_IF_ERROR(context->allocate_temp(                                      DT_FLOAT, TensorShape({n_pairs * BATCH}), &projected_tensor));          constexpr int kPairsPerTile = 32;                                          TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             ProjectCompactBatchTilesKernel<T, kBasis, BATCH, kPairsPerTile>,            dim3(static_cast<unsigned>((n_pairs + kPairsPerTile - 1) /                                             kPairsPerTile), BATCH / 32),                     256, 0, device.stream(), n_post, n_basis, n_pairs,                          pair_posts.flat<uint32>().data(), pair_types.flat<uint8>().data(),          current_grad.flat<T>().data(), basis.flat<float>().data(),                      projected_tensor.flat<float>().data()));                                constexpr int kWarps = 2;                                                  constexpr int kTile = 32;                                                  const uint32 splits = RowSplitCount(n_rows);                                TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             WeightBackwardPackedLargeKernel<T, BATCH, kWarps, kTile>,                  dim3(static_cast<unsigned>(n_rows), splits), 32 * kWarps, 0,                device.stream(), activity.dim_size(1), activity.flat<T>().data(),           projected_tensor.flat<float>().data(), pair_ids.flat<uint32>().data(),         edge_ids.flat<uint32>().data(), row_splits.flat<uint32>().data(),           nonempty_rows.flat<uint32>().data(), n_rows, splits,                        weight_grad->flat<float>().data()));                                    return OkStatus();                                                        } while (false)
  if (kCompact && kBasis == 4 && pair_posts.NumElements() > 0) {
    switch (batch) {
      case 64: LAUNCH_COMPACT_WEIGHT_LARGE(64);
      case 128: LAUNCH_COMPACT_WEIGHT_LARGE(128);
      case 256: LAUNCH_COMPACT_WEIGHT_LARGE(256);
      case 512: LAUNCH_COMPACT_WEIGHT_LARGE(512);
    }
  }
#undef LAUNCH_COMPACT_WEIGHT_LARGE
  // Every other batch with four bases. Below 32 (not a power of two) the lanes
  // are added in order instead of by the butterfly: that is the order in which
  // the atomic 4-sample tiles this replaces usually land (see
  // BkgWeightBackwardIncomingKernel), now fixed.
  if (kCompact && pair_posts.NumElements() > 0 &&
      ((kBasis == 0 && batch >= 3) || kBasis == 4)) {
    Tensor projected_tensor;
    const int64_t n_pairs = pair_posts.NumElements();
    TF_RETURN_IF_ERROR(context->allocate_temp(
        DT_FLOAT, TensorShape({n_pairs * batch}), &projected_tensor));
    constexpr int kPairsPerTile = 32;
    const int64_t batch_tiles = (batch + 31) / 32;
    TF_RETURN_IF_ERROR(GpuLaunchKernel(
        ProjectGenericPairsKernel<T, kBasis, kPairsPerTile>,
        dim3(static_cast<unsigned>((n_pairs + kPairsPerTile - 1) / kPairsPerTile),
             static_cast<unsigned>(batch_tiles)),
        256, 0, device.stream(), batch, n_post, n_basis, n_pairs,
        pair_posts.flat<uint32>().data(), pair_types.flat<uint8>().data(),
        current_grad.flat<T>().data(), basis.flat<float>().data(),
        projected_tensor.flat<float>().data()));
    constexpr int kWarps = 2;
    constexpr int kTile = 32;
    const uint32 splits = RowSplitCount(n_rows);
    TF_RETURN_IF_ERROR(GpuLaunchKernel(
        kBasis == 4 && batch < 32 ? GenericWeightDirectKernel<T, kWarps, kTile, true>
                                  : GenericWeightDirectKernel<T, kWarps, kTile, false>,
        dim3(static_cast<unsigned>(n_rows), splits), 32 * kWarps, 0,
        device.stream(), batch, activity.dim_size(1), activity.flat<T>().data(),
        projected_tensor.flat<float>().data(), pair_ids.flat<uint32>().data(),
        edge_ids.flat<uint32>().data(), row_splits.flat<uint32>().data(),
        nonempty_rows.flat<uint32>().data(), n_rows, splits,
        weight_grad->flat<float>().data()));
    return OkStatus();
  }
  const uint32 splits = RowSplitCount(n_rows);
  // kDirectSpan samples per launch; see WeightBackwardDirect.
#define LAUNCH_DIRECT_SPAN(TILE, GUARD)                                              \
  TF_RETURN_IF_ERROR(GpuLaunchKernel(                                                \
      (DirectWeightKernel<T, kBasis, TILE, GUARD>()),                                \
      dim3(static_cast<unsigned>(n_rows), splits), LaunchThreads<T>(), 0,            \
      device.stream(), batch, static_cast<int>(first), activity.dim_size(1), n_post, \
      n_basis, activity.flat<T>().data(), current_grad.flat<T>().data(),             \
      post_ids.flat<uint32>().data(), synapse_types.flat<uint8>().data(),            \
      row_splits.flat<uint32>().data(), edge_ids.flat<uint32>().data(),              \
      nonempty_rows.flat<uint32>().data(), n_rows, splits,                           \
      basis.flat<float>().data(), weight_grad->flat<float>().data()))
#define LAUNCH_DIRECT(TILE)                                                          \
  case TILE:                                                                         \
    for (int64_t first = 0; first < batch; first += kDirectSpan) {                   \
      if (first + kDirectSpan <= batch) {                                            \
        LAUNCH_DIRECT_SPAN(TILE, false);                                             \
      } else {                                                                       \
        LAUNCH_DIRECT_SPAN(TILE, true);                                              \
      }                                                                              \
    }                                                                                \
    return OkStatus()
  switch (DirectWeightTile(batch, n_rows)) {
    LAUNCH_DIRECT(1);
    LAUNCH_DIRECT(2);
    LAUNCH_DIRECT(4);
    LAUNCH_DIRECT(8);
    LAUNCH_DIRECT(16);
    LAUNCH_DIRECT(32);
  }
#undef LAUNCH_DIRECT
#undef LAUNCH_DIRECT_SPAN
  return errors::Internal("unsupported direct weight-gradient tile");
}

template <typename T, int kBasis>
Status LaunchActivityBackward(
    OpKernelContext* context, const Tensor& current_grad, const Tensor& weights,
    const Tensor& post_ids, const Tensor& synapse_types,
    const Tensor& row_splits, const Tensor& edge_ids,
    const Tensor& nonempty_rows, const Tensor& basis, const Tensor& pair_ids,
    const Tensor& pair_posts, const Tensor& pair_types, int n_post,
    Tensor* activity_grad) {
  const int64_t n_rows = nonempty_rows.NumElements();
  const int64_t batch = current_grad.dim_size(0) / n_post;
  if (batch == 0 || n_rows == 0) return OkStatus();
  const int n_basis = basis.dim_size(1);
  auto device = context->eigen_device<GPUDevice>();
  if (std::is_same<T, Eigen::half>::value && kBasis == 4 &&
      pair_posts.NumElements() > 0 && batch <= 32 && (batch & (batch - 1)) == 0) {
#define LAUNCH_COMPACT_ACTIVITY(BATCH, PACK) do {                              Tensor projected_tensor;                                                   const int64_t projected_elements = pair_posts.NumElements() * BATCH;       TF_RETURN_IF_ERROR(context->allocate_temp(                                      DT_FLOAT, TensorShape({projected_elements}), &projected_tensor));       constexpr int kPairsPerTile = 32;                                          TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             ProjectCompactTiledKernel<T, kBasis, BATCH, kPairsPerTile>,                 static_cast<int>((pair_posts.NumElements() + kPairsPerTile - 1) /                            kPairsPerTile),                                            256, 0, device.stream(), n_post, n_basis, pair_posts.NumElements(),         pair_posts.flat<uint32>().data(), pair_types.flat<uint8>().data(),          current_grad.flat<T>().data(), basis.flat<float>().data(),                      projected_tensor.flat<float>().data()));                                constexpr int kWarps = 2;                                                  constexpr int kTile = 32;                                                  const uint32 splits = RowSplitCount(n_rows);                                Tensor scratch_tensor;                                                      float* scratch = nullptr;                                                   const int64_t elements = activity_grad->NumElements();                      if (splits > 1) {                                                             TF_RETURN_IF_ERROR(context->allocate_temp(                                      DT_FLOAT, TensorShape({elements}), &scratch_tensor));                   scratch = scratch_tensor.flat<float>().data();                              cudaMemsetAsync(scratch, 0, elements * sizeof(float), device.stream());     }                                                                           TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             ActivityBackwardPackedKernel<T, BATCH, PACK, kWarps, kTile>,                dim3(static_cast<unsigned>(n_rows), splits), 32 * kWarps, 0,                 device.stream(), row_splits.NumElements() - 1,                              projected_tensor.flat<float>().data(), weights.flat<float>().data(),         pair_ids.flat<uint32>().data(), edge_ids.flat<uint32>().data(),             row_splits.flat<uint32>().data(), nonempty_rows.flat<uint32>().data(),         n_rows, splits, scratch, activity_grad->flat<T>().data()));              if (scratch != nullptr) {                                                     TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             CastActivityGradKernel<T>, static_cast<int>((elements + 255) / 256),           256, 0, device.stream(), elements, scratch,                                 activity_grad->flat<T>().data()));                                    }                                                                           return OkStatus();                                                        } while (false)
    switch (batch) {
      case 1: LAUNCH_COMPACT_ACTIVITY(1, 1);
      case 2: LAUNCH_COMPACT_ACTIVITY(2, 2);
      case 4: LAUNCH_COMPACT_ACTIVITY(4, 4);
      case 8: LAUNCH_COMPACT_ACTIVITY(8, 4);
      case 16: LAUNCH_COMPACT_ACTIVITY(16, 4);
      case 32: LAUNCH_COMPACT_ACTIVITY(32, 4);
    }
#undef LAUNCH_COMPACT_ACTIVITY
  }
#define LAUNCH_COMPACT_ACTIVITY_LARGE(BATCH) do {                              Tensor projected_tensor;                                                   const int64_t n_pairs = pair_posts.NumElements();                          TF_RETURN_IF_ERROR(context->allocate_temp(                                      DT_FLOAT, TensorShape({n_pairs * BATCH}), &projected_tensor));          constexpr int kPairsPerTile = 32;                                          TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             ProjectCompactBatchTilesKernel<T, kBasis, BATCH, kPairsPerTile>,            dim3(static_cast<unsigned>((n_pairs + kPairsPerTile - 1) /                                             kPairsPerTile), BATCH / 32),                     256, 0, device.stream(), n_post, n_basis, n_pairs,                          pair_posts.flat<uint32>().data(), pair_types.flat<uint8>().data(),          current_grad.flat<T>().data(), basis.flat<float>().data(),                      projected_tensor.flat<float>().data()));                                constexpr int kWarps = 2;                                                  constexpr int kTile = 32;                                                  const uint32 splits = RowSplitCount(n_rows);                                Tensor scratch_tensor;                                                      float* scratch = nullptr;                                                   const int64_t elements = activity_grad->NumElements();                      if (splits > 1) {                                                             TF_RETURN_IF_ERROR(context->allocate_temp(                                      DT_FLOAT, TensorShape({elements}), &scratch_tensor));                   scratch = scratch_tensor.flat<float>().data();                              cudaMemsetAsync(scratch, 0, elements * sizeof(float), device.stream());     }                                                                           TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             ActivityBackwardPackedLargeKernel<T, BATCH, kWarps, kTile>,                dim3(static_cast<unsigned>(n_rows), splits, BATCH / 32),                    32 * kWarps, 0, device.stream(), row_splits.NumElements() - 1,              projected_tensor.flat<float>().data(), weights.flat<float>().data(),         pair_ids.flat<uint32>().data(), edge_ids.flat<uint32>().data(),             row_splits.flat<uint32>().data(), nonempty_rows.flat<uint32>().data(),         n_rows, splits, scratch, activity_grad->flat<T>().data()));              if (scratch != nullptr) {                                                     TF_RETURN_IF_ERROR(GpuLaunchKernel(                                             CastActivityGradKernel<T>, static_cast<int>((elements + 255) / 256),           256, 0, device.stream(), elements, scratch,                                 activity_grad->flat<T>().data()));                                    }                                                                           return OkStatus();                                                        } while (false)
  if (std::is_same<T, Eigen::half>::value && kBasis == 4 &&
      pair_posts.NumElements() > 0) {
    switch (batch) {
      case 64: LAUNCH_COMPACT_ACTIVITY_LARGE(64);
      case 128: LAUNCH_COMPACT_ACTIVITY_LARGE(128);
      case 256: LAUNCH_COMPACT_ACTIVITY_LARGE(256);
      case 512: LAUNCH_COMPACT_ACTIVITY_LARGE(512);
    }
  }
#undef LAUNCH_COMPACT_ACTIVITY_LARGE
  // Short, numerous rows benefit from the same projection and 64-thread
  // row reduction as the specialized path, including non-power-of-two batches.
  // Keep the direct fallback for small row counts (e.g. dense BKG), where
  // projection and split-row reduction add more overhead than they save.
  if (std::is_same<T, Eigen::half>::value && pair_posts.NumElements() > 0 &&
      ((kBasis == 0 && batch >= 3) ||
       (kBasis == 4 && (batch >= 32 ||
                        (batch >= 3 && RowSplitCount(n_rows) == 1))))) {
    Tensor projected_tensor;
    const int64_t n_pairs = pair_posts.NumElements();
    TF_RETURN_IF_ERROR(context->allocate_temp(
        DT_FLOAT, TensorShape({n_pairs * batch}), &projected_tensor));
    constexpr int kPairsPerTile = 32;
    const int64_t batch_tiles = (batch + 31) / 32;
    TF_RETURN_IF_ERROR(GpuLaunchKernel(
        ProjectGenericPairsKernel<T, kBasis, kPairsPerTile>,
        dim3(static_cast<unsigned>((n_pairs + kPairsPerTile - 1) / kPairsPerTile),
             static_cast<unsigned>(batch_tiles)),
        256, 0, device.stream(), batch, n_post, n_basis, n_pairs,
        pair_posts.flat<uint32>().data(), pair_types.flat<uint8>().data(),
        current_grad.flat<T>().data(), basis.flat<float>().data(),
        projected_tensor.flat<float>().data()));
    constexpr int kWarps = 2;
    constexpr int kTile = 32;
    const uint32 splits = RowSplitCount(n_rows);
    Tensor scratch_tensor;
    float* scratch = nullptr;
    const int64_t elements = activity_grad->NumElements();
    if (splits > 1) {
      TF_RETURN_IF_ERROR(context->allocate_temp(
          DT_FLOAT, TensorShape({elements}), &scratch_tensor));
      scratch = scratch_tensor.flat<float>().data();
      cudaMemsetAsync(scratch, 0, elements * sizeof(float), device.stream());
    }
    TF_RETURN_IF_ERROR(GpuLaunchKernel(
        GenericActivityPackedKernel<T, kWarps, kTile>,
        dim3(static_cast<unsigned>(n_rows), splits,
             static_cast<unsigned>(batch_tiles)),
        32 * kWarps, 0, device.stream(), batch,
        row_splits.NumElements() - 1, projected_tensor.flat<float>().data(),
        weights.flat<float>().data(), pair_ids.flat<uint32>().data(),
        edge_ids.flat<uint32>().data(), row_splits.flat<uint32>().data(),
        nonempty_rows.flat<uint32>().data(), n_rows, splits, scratch,
        activity_grad->flat<T>().data()));
    if (scratch != nullptr) {
      TF_RETURN_IF_ERROR(GpuLaunchKernel(
          CastActivityGradKernel<T>, static_cast<int>((elements + 255) / 256),
          256, 0, device.stream(), elements, scratch,
          activity_grad->flat<T>().data()));
    }
    return OkStatus();
  }
  constexpr int kRuntimeTile = 4;
  const int64_t tiles = (batch + kRuntimeTile - 1) / kRuntimeTile;
  return GpuLaunchKernel(
      ActivityBackwardKernel<T, kBasis, kRuntimeTile>,
      static_cast<int>(tiles * n_rows), 256, 0, device.stream(), batch,
      row_splits.NumElements() - 1, n_post, n_basis,
      current_grad.flat<T>().data(), weights.flat<float>().data(),
      post_ids.flat<uint32>().data(), synapse_types.flat<uint8>().data(),
      row_splits.flat<uint32>().data(), edge_ids.flat<uint32>().data(),
      nonempty_rows.flat<uint32>().data(), n_rows, basis.flat<float>().data(),
      activity_grad->flat<T>().data());
}

// The weight gradient has two implementations, and the connectivity picks one:
// - event driven (event_weight_grad.cuh) for sparse activity such as LGN, where
//   only rows with an active sample are visited;
// - the dense compact pair-projected SDDMM for dense activity such as the
//   Poisson BKG input, where every row is active in every step and the event
//   path would skip nothing and gather the upstream gradient per edge instead.
template <typename T>
class ExternalCsrWeightBackwardOp : public OpKernel {
 public:
  explicit ExternalCsrWeightBackwardOp(OpKernelConstruction* context)
      : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("n_post", &n_post_));
    OP_REQUIRES_OK(context, context->GetAttr("n_edges", &n_edges_));
    OP_REQUIRES_OK(context, context->GetAttr("sparse_activity", &sparse_activity_));
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& activity = context->input(0);
    const Tensor& current_grad = context->input(1);
    const Tensor& post_ids = context->input(2);
    const Tensor& synapse_types = context->input(3);
    const Tensor& row_splits = context->input(4);
    const Tensor& edge_ids = context->input(5);
    const Tensor& nonempty_rows = context->input(6);
    const Tensor& basis = context->input(7);
    const Tensor& pair_ids = context->input(8);
    const Tensor& pair_posts = context->input(9);
    const Tensor& pair_types = context->input(10);
    OP_REQUIRES(context, activity.dims() == 2 && basis.dims() == 2,
                errors::InvalidArgument("activity and basis must be rank two"));
    OP_REQUIRES(context, basis.dim_size(1) > 0,
                errors::InvalidArgument("basis dimension must be positive"));
    OP_REQUIRES(context,
                current_grad.dims() == 2 &&
                    current_grad.dim_size(0) == activity.dim_size(0) * n_post_ &&
                    current_grad.dim_size(1) == basis.dim_size(1),
                errors::InvalidArgument("current_grad has an incompatible shape"));
    OP_REQUIRES(context,
                row_splits.NumElements() == activity.dim_size(1) + 1,
                errors::InvalidArgument("row_splits does not match activity width"));
    OP_REQUIRES(context, post_ids.NumElements() == n_edges_ &&
                                 synapse_types.NumElements() == n_edges_ &&
                                 edge_ids.NumElements() ==
                                     n_edges_ * kEdgeIdsPerEdge,
                errors::InvalidArgument("edge metadata size mismatch"));
    OP_REQUIRES(context,
                sparse_activity_ || (pair_ids.NumElements() == n_edges_ &&
                                     pair_posts.NumElements() == pair_types.NumElements()),
                errors::InvalidArgument(
                    "the dense weight backward needs the per-edge pair projection"));
    Tensor* weight_grad;
    OP_REQUIRES_OK(context, context->allocate_output(
                                0, TensorShape({n_edges_}), &weight_grad));
    if (sparse_activity_) {
#define LAUNCH_EVENT(BASIS)                                                          OP_REQUIRES_OK(context, LaunchEventWeightGrad<T, BASIS>(                                                      context, activity, current_grad, basis, post_ids,                                synapse_types, row_splits, edge_ids, n_post_,                                    weight_grad))
      if (basis.dim_size(1) == 4) {
        LAUNCH_EVENT(4);
      } else {
        LAUNCH_EVENT(0);
      }
#undef LAUNCH_EVENT
      return;
    }
#define LAUNCH_DENSE(BASIS)                                                          OP_REQUIRES_OK(context, LaunchWeightBackward<T, BASIS>(                                                       context, activity, current_grad, post_ids,                                       synapse_types, row_splits, edge_ids, nonempty_rows,                               basis, pair_ids, pair_posts, pair_types, n_post_,                                weight_grad))
    if (basis.dim_size(1) == 4) {
      LAUNCH_DENSE(4);
    } else {
      LAUNCH_DENSE(0);
    }
#undef LAUNCH_DENSE
  }

 private:
  int n_post_;
  int n_edges_;
  bool sparse_activity_ = true;
};

// The BKG weight gradient from the fixed-four incoming CSR (BkgCsrForward's
// metadata), bit for bit what ExternalCsrWeightBackward's compact large-batch
// path (ProjectCompactBatchTilesKernel + WeightBackwardPackedLargeKernel)
// returns, without the [pairs, batch] FP32 projection it writes and reads back.
// That path gives edge e
//   sum over lanes s = 0..7 of p_s,  p_s = sum over tiles t, then i = 0..3 of
//   P(b) * a(b) (b = 32 t + 4 s + i, one FMA each, from 0),
// with P(b) the BasisProjection of the upstream row (b, post) onto the edge's
// type, reduced over the lanes by a butterfly whose tree is
// ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)) up to the order of each
// two-term sum. One thread here owns a post: it reads each of its upstream
// rows once (consecutive threads, consecutive posts: coalesced) and keeps the
// four edges' lane partials in registers, adding each p_s's terms in the same
// order.
// `kBatch == 0` takes any batch at run time with the same map, skipping the
// samples past the batch. That is also the order of the dense operator's other
// paths: GenericWeightDirectKernel (batch > 32 outside 64/128/256/512) has
// these lanes and this tree, and WeightBackwardPackedKernel (batch 1, 2, 4,
// ..., 32) sums its populated lanes with the same tree, the empty lanes here
// adding exact zeros. At the other batches below 32 both add the lanes in lane
// order: the order in which the 4-sample tiles of the atomic kernels they
// replaced usually landed (measured: most frequent), now deterministic.
template <typename T, int kBatch, bool kStaged>
__global__ __launch_bounds__(128) void BkgWeightBackwardIncomingKernel(
    int64_t batch_size, int64_t n_post, int64_t n_pre, const T* activity,
    const T* current_grad, const uint32* incoming_pre_ids,
    const uint32* incoming_edge_ids, const uint8* incoming_types,
    const float* basis, float* weight_grad) {
  constexpr int kEdges = 4, kLanes = 8, kPack = 4;
  const int64_t batch = kBatch > 0 ? kBatch : batch_size;
  const bool lane_order = kBatch == 0 && batch < 32 && (batch & (batch - 1)) != 0;
  // The [batch, n_pre] activity (12.8 KB at batch 64) is gathered four times
  // per sample and post: read it from shared memory when it fits.
  extern __shared__ unsigned char staged_bytes[];
  if constexpr (kStaged) {
    T* staged = reinterpret_cast<T*>(staged_bytes);
    for (int64_t i = threadIdx.x; i < batch * n_pre; i += blockDim.x) staged[i] = activity[i];
    __syncthreads();
    activity = staged;
  }
  for (int64_t post = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       post < n_post; post += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    uint32 pre[kEdges];
    float row[kEdges][4];  // basis[type], in registers for the 64 samples
#pragma unroll
    for (int k = 0; k < kEdges; ++k) {
      pre[k] = incoming_pre_ids[kEdges * post + k];
      const int type = incoming_types[kEdges * post + k];
#pragma unroll
      for (int r = 0; r < 4; ++r) row[k][r] = basis[type * 4 + r];
    }
    float partial[kEdges][kLanes] = {};
    // An int tile counter, as the fixed-batch kernels had before the runtime
    // batch: an int64 one costs them ~4 % (extra 64-bit index arithmetic).
    const int tiles = kBatch > 0 ? kBatch / 32 : static_cast<int>((batch + 31) / 32);
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
#pragma unroll
      for (int lane = 0; lane < kLanes; ++lane) {
#pragma unroll
        for (int i = 0; i < kPack; ++i) {
          const int64_t b = tile * 32 + lane * kPack + i;
          if (kBatch == 0 && b >= batch) continue;
          const T* upstream = current_grad + (b * n_post + post) * 4;
          float up[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) up[r] = AsFloat(upstream[r]);
#pragma unroll
          for (int k = 0; k < kEdges; ++k) {
            // BasisProjection<T, 4>::Apply's sum, term by term.
            float value = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) value += up[r] * row[k][r];
            const float sample = AsFloat(activity[b * n_pre + pre[k]]);
            partial[k][lane] += value * sample;
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kEdges; ++k) {
      const float* p = partial[k];
      float sum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
      if (lane_order) {
        sum = p[0];
#pragma unroll
        for (int lane = 1; lane < kLanes; ++lane) sum += p[lane];
      }
      // A plain store: the scattered 4-byte writes then merge in L2 instead of
      // each streaming a partial sector to DRAM.
      weight_grad[incoming_edge_ids[kEdges * post + k]] = sum;
    }
  }
}

// The FP32 form: ExternalCsrWeightBackward's FP32 (direct) order instead of
// the lanes, i.e. WeightBackwardDirect's sums with its tile kTile, so
// the two agree bit for bit. One thread per post, as above.
template <typename T, int kTile, bool kStaged>
__global__ __launch_bounds__(128) void BkgWeightBackwardIncomingTiledKernel(
    int64_t batch_size, int64_t n_post, int64_t n_pre, const T* activity,
    const T* current_grad, const uint32* incoming_pre_ids,
    const uint32* incoming_edge_ids, const uint8* incoming_types,
    const float* basis, float* weight_grad) {
  constexpr int kEdges = 4;
  extern __shared__ unsigned char staged_bytes[];
  if constexpr (kStaged) {
    T* staged = reinterpret_cast<T*>(staged_bytes);
    for (int64_t i = threadIdx.x; i < batch_size * n_pre; i += blockDim.x) {
      staged[i] = activity[i];
    }
    __syncthreads();
    activity = staged;
  }
  for (int64_t post = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       post < n_post; post += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    uint32 pre[kEdges];
    float row[kEdges][4];
#pragma unroll
    for (int k = 0; k < kEdges; ++k) {
      pre[k] = incoming_pre_ids[kEdges * post + k];
      const int type = incoming_types[kEdges * post + k];
#pragma unroll
      for (int r = 0; r < 4; ++r) row[k][r] = basis[type * 4 + r];
    }
    float total[kEdges] = {};
    // As in WeightBackwardDirect: only the last, partial tile is guarded.
    const auto add_tile = [&](int first, auto guard) {
      float tile[kEdges] = {};
#pragma unroll
      for (int offset = 0; offset < kTile; ++offset) {
        const int b = first + offset;
        if (decltype(guard)::value && b >= batch_size) continue;
        const T* upstream = current_grad + (b * n_post + post) * 4;
        float up[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) up[r] = AsFloat(upstream[r]);
#pragma unroll
        for (int k = 0; k < kEdges; ++k) {
          // BasisProjection<T, 4>::Apply's sum, term by term.
          float value = 0.0f;
#pragma unroll
          for (int r = 0; r < 4; ++r) value += up[r] * row[k][r];
          tile[k] += value * AsFloat(activity[b * n_pre + pre[k]]);
        }
      }
#pragma unroll
      for (int k = 0; k < kEdges; ++k) {
        if (batch_size <= kTile) {
          total[k] = tile[k];
        } else if (tile[k] != 0.0f) {
          total[k] += tile[k];
        }
      }
    };
    const int full = static_cast<int>(batch_size / kTile * kTile);
    for (int first = 0; first < full; first += kTile) add_tile(first, std::false_type());
    if (full < batch_size) add_tile(full, std::true_type());
#pragma unroll
    for (int k = 0; k < kEdges; ++k) {
      weight_grad[incoming_edge_ids[kEdges * post + k]] = total[k];
    }
  }
}

// Validates and launches BkgWeightBackwardIncomingKernel for the tensor and the
// resource operator, which differ only in where the incoming CSR lives.
template <typename T>
Status LaunchBkgIncomingWeightBackward(
    OpKernelContext* context, const Tensor& activity, const Tensor& current_grad,
    const Tensor& incoming_pre_ids, const Tensor& incoming_edge_ids,
    const Tensor& incoming_types, const Tensor& basis, int n_post, int n_edges,
    Tensor* weight_grad) {
  if (activity.dims() != 2 || basis.dims() != 2 || basis.dim_size(1) != 4) {
    return errors::InvalidArgument("activity must be rank two and basis [types, 4]");
  }
  const int64_t batch = activity.dim_size(0);
  if (current_grad.dims() != 2 || current_grad.dim_size(0) != batch * n_post ||
      current_grad.dim_size(1) != 4) {
    return errors::InvalidArgument("current_grad has an incompatible shape");
  }
  if (n_edges != 4 * static_cast<int64_t>(n_post) ||
      incoming_pre_ids.NumElements() != n_edges ||
      incoming_edge_ids.NumElements() != n_edges ||
      incoming_types.NumElements() != n_edges) {
    return errors::InvalidArgument("the incoming CSR must hold four edges per post");
  }
  auto device = context->eigen_device<GPUDevice>();
  const int blocks = static_cast<int>(std::min<int64_t>((n_post + 127) / 128, 65535));
  const int64_t staged_bytes = activity.NumElements() * static_cast<int64_t>(sizeof(T));
  const bool staged = staged_bytes <= 32 * 1024;
#define LAUNCH_INCOMING(BATCH)                                                       \
  return GpuLaunchKernel(                                                            \
      staged ? BkgWeightBackwardIncomingKernel<T, BATCH, true>                       \
             : BkgWeightBackwardIncomingKernel<T, BATCH, false>,                     \
      blocks, 128, staged ? staged_bytes : 0, device.stream(), batch,                \
      static_cast<int64_t>(n_post), activity.dim_size(1), activity.flat<T>().data(), \
      current_grad.flat<T>().data(), incoming_pre_ids.flat<uint32>().data(),         \
      incoming_edge_ids.flat<uint32>().data(), incoming_types.flat<uint8>().data(),  \
      basis.flat<float>().data(), weight_grad->flat<float>().data())
#define LAUNCH_INCOMING_TILED(TILE)                                                  \
  case TILE:                                                                         \
    return GpuLaunchKernel(                                                          \
        staged ? BkgWeightBackwardIncomingTiledKernel<T, TILE, true>                 \
               : BkgWeightBackwardIncomingTiledKernel<T, TILE, false>,               \
        blocks, 128, staged ? staged_bytes : 0, device.stream(), batch,              \
        static_cast<int64_t>(n_post), activity.dim_size(1), activity.flat<T>().data(), \
        current_grad.flat<T>().data(), incoming_pre_ids.flat<uint32>().data(),       \
        incoming_edge_ids.flat<uint32>().data(), incoming_types.flat<uint8>().data(), \
        basis.flat<float>().data(), weight_grad->flat<float>().data())
  if constexpr (!std::is_same<T, Eigen::half>::value) {
    // The dense operator's FP32 tile. Its row count is that of the non-empty
    // pre-CSR rows, at most n_pre; it only matters at batch 512 from 1,024
    // rows on, which a fixed-four BKG (n_pre == 100) never reaches.
    switch (DirectWeightTile(batch, activity.dim_size(1))) {
      LAUNCH_INCOMING_TILED(1);
      LAUNCH_INCOMING_TILED(2);
      LAUNCH_INCOMING_TILED(4);
      LAUNCH_INCOMING_TILED(8);
      LAUNCH_INCOMING_TILED(16);
      LAUNCH_INCOMING_TILED(32);
    }
    return errors::Internal("unsupported direct weight-gradient tile");
  } else {
    switch (batch) {
      case 64: LAUNCH_INCOMING(64);
      case 128: LAUNCH_INCOMING(128);
      case 256: LAUNCH_INCOMING(256);
      case 512: LAUNCH_INCOMING(512);
      default: LAUNCH_INCOMING(0);
    }
  }
#undef LAUNCH_INCOMING_TILED
#undef LAUNCH_INCOMING
}

template <typename T>
class BkgCsrWeightBackwardOp : public OpKernel {
 public:
  explicit BkgCsrWeightBackwardOp(OpKernelConstruction* context) : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("n_post", &n_post_));
    OP_REQUIRES_OK(context, context->GetAttr("n_edges", &n_edges_));
  }

  void Compute(OpKernelContext* context) override {
    Tensor* weight_grad;
    OP_REQUIRES_OK(context, context->allocate_output(0, TensorShape({n_edges_}), &weight_grad));
    OP_REQUIRES_OK(context, LaunchBkgIncomingWeightBackward<T>(
                                context, context->input(0), context->input(1),
                                context->input(2), context->input(3), context->input(4),
                                context->input(5), n_post_, n_edges_, weight_grad));
  }

 private:
  int n_post_;
  int n_edges_;
};

template <typename T>
class ExternalCsrActivityBackwardOp : public OpKernel {
 public:
  explicit ExternalCsrActivityBackwardOp(OpKernelConstruction* context)
      : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("n_post", &n_post_));
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& current_grad = context->input(0);
    const Tensor& weights = context->input(1);
    const Tensor& post_ids = context->input(2);
    const Tensor& synapse_types = context->input(3);
    const Tensor& row_splits = context->input(4);
    const Tensor& edge_ids = context->input(5);
    const Tensor& nonempty_rows = context->input(6);
    const Tensor& basis = context->input(7);
    const Tensor& pair_ids = context->input(8);
    const Tensor& pair_posts = context->input(9);
    const Tensor& pair_types = context->input(10);
    OP_REQUIRES(context, current_grad.dims() == 2 && basis.dims() == 2,
                errors::InvalidArgument("current_grad and basis must be rank two"));
    OP_REQUIRES(context, current_grad.dim_size(0) % n_post_ == 0 &&
                                 current_grad.dim_size(1) == basis.dim_size(1),
                errors::InvalidArgument("current_grad has an incompatible shape"));
    OP_REQUIRES(context, row_splits.NumElements() >= 2,
                errors::InvalidArgument("row_splits must describe at least one row"));
    OP_REQUIRES(context, post_ids.NumElements() == weights.NumElements() &&
                                 synapse_types.NumElements() == weights.NumElements() &&
                                 pair_ids.NumElements() == weights.NumElements() &&
                                 edge_ids.NumElements() ==
                                     weights.NumElements() * kEdgeIdsPerEdge,
                errors::InvalidArgument("edge metadata size mismatch"));
    OP_REQUIRES(context, pair_posts.NumElements() == pair_types.NumElements(),
                errors::InvalidArgument("pair metadata size mismatch"));
    Tensor* activity_grad;
    const int64_t batch = current_grad.dim_size(0) / n_post_;
    const int64_t n_pre = row_splits.NumElements() - 1;
    OP_REQUIRES_OK(context, context->allocate_output(
                                0, TensorShape({batch, n_pre}), &activity_grad));
    auto device = context->eigen_device<GPUDevice>();
    cudaMemsetAsync(activity_grad->flat<T>().data(), 0,
                    activity_grad->NumElements() * sizeof(T), device.stream());
    if (basis.dim_size(1) == 4) {
      OP_REQUIRES_OK(context, LaunchActivityBackward<T, 4>(
                                  context, current_grad, weights, post_ids,
                                  synapse_types, row_splits, edge_ids,
                                  nonempty_rows, basis, pair_ids,
                                  pair_posts, pair_types, n_post_, activity_grad));
    } else {
      OP_REQUIRES_OK(context, LaunchActivityBackward<T, 0>(
                                  context, current_grad, weights, post_ids,
                                  synapse_types, row_splits, edge_ids,
                                  nonempty_rows, basis, pair_ids,
                                  pair_posts, pair_types, n_post_, activity_grad));
    }
  }

 private:
  int n_post_;
};

#ifndef V1_KERNEL_IMPLEMENTATION_ONLY
#define REGISTER_BKG_TYPE(T)                                           \
  REGISTER_KERNEL_BUILDER(                                             \
      Name("BkgCsrForward").Device(DEVICE_GPU).TypeConstraint<T>("T"), \
      BkgCsrForwardOp<T>);

TF_CALL_half(REGISTER_BKG_TYPE);
TF_CALL_float(REGISTER_BKG_TYPE);
#undef REGISTER_BKG_TYPE

#define REGISTER_BKG_WEIGHT_BACKWARD_TYPE(T)                                  \
  REGISTER_KERNEL_BUILDER(                                                    \
      Name("BkgCsrWeightBackward").Device(DEVICE_GPU).TypeConstraint<T>("T"), \
      BkgCsrWeightBackwardOp<T>);
TF_CALL_half(REGISTER_BKG_WEIGHT_BACKWARD_TYPE);
TF_CALL_float(REGISTER_BKG_WEIGHT_BACKWARD_TYPE);
#undef REGISTER_BKG_WEIGHT_BACKWARD_TYPE

#define REGISTER_TYPE(T)                                                \
  REGISTER_KERNEL_BUILDER(                                             \
      Name("ExternalCsrWeightBackward")                               \
          .Device(DEVICE_GPU)                                          \
          .TypeConstraint<T>("T"),                                    \
      ExternalCsrWeightBackwardOp<T>);

#define REGISTER_ACTIVITY_TYPE(T)                                       \
  REGISTER_KERNEL_BUILDER(                                              \
      Name("ExternalCsrActivityBackward")                             \
          .Device(DEVICE_GPU)                                           \
          .TypeConstraint<T>("T"),                                    \
      ExternalCsrActivityBackwardOp<T>);

TF_CALL_half(REGISTER_TYPE);
TF_CALL_float(REGISTER_TYPE);
#undef REGISTER_TYPE
TF_CALL_half(REGISTER_ACTIVITY_TYPE);
TF_CALL_float(REGISTER_ACTIVITY_TYPE);
#undef REGISTER_ACTIVITY_TYPE
#endif

#endif
