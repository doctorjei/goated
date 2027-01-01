// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// NVRTC / hipRTC kernels of Goat experts. K_TYPE: the GGUF type of the weights, K_BLOCKS: blocks of 128 weights in a row
//   KERNEL_KIND == 0: goat_gate_up_rtc (K_TYPE, K_BLOCKS)
//   KERNEL_KIND == 1: goat_down_rtc (K_TYPE, K_BLOCKS)
//   KERNEL_KIND == 2: goat_group_count_rtc
//   KERNEL_KIND == 3: goat_group_scan_rtc
//   KERNEL_KIND == 4: goat_group_scatter_rtc
//   KERNEL_KIND == 5: goat_rotate_input_rtc
//   KERNEL_KIND == 6: goat_gate_up_prompt_rtc (K_TYPE, K_BLOCKS, K_TOKENS: tokens of a work item)
//   KERNEL_KIND == 7: goat_down_prompt_rtc (K_TYPE, K_BLOCKS, K_TOKENS: tokens of a work item)
//   KERNEL_KIND == 8: goat_combine_rtc
//
// After the published i4r expert decode specification,
// https://github.com/doctorjei/i4r-expert-decode-halogen.
//
// Batches of up to kMaxDecodeTokens tokens and longer ones have kernels of
// their own. In both a workgroup owns whole 128-row tiles of an expert's
// output and finishes them: the Hadamard rotations, SwiGLU, and in decode the
// combine over the token's experts and the gated shared expert.

#include "rtc_goat_format.cuh"

namespace goat
{

RTC_INLINE float Silu(float x) {
  return x / (1.0f + __expf(-x));
}

RTC_INLINE float Sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

/// One stage of a Hadamard transform across a wave.
RTC_INLINE float Butterfly(float v, int offset) {
  const int lane = threadIdx.x & (kWave - 1);
  const float p = rtc_shfl_xor(v, offset);
  return (lane & offset) ? (p - v) : (v + p);
}

// Orthonormal 128-point Walsh-Hadamard transform over one wave: lane l holds
// v[j] = block[l + 32 j].
RTC_INLINE void Fwht128Wave(float v[4]) {
RTC_UNROLL
  for (int s = 1; s < kWave; s <<= 1)
RTC_UNROLL
    for (int j = 0; j < 4; ++j)
      v[j] = Butterfly(v[j], s);
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  const float a = v[0] + v[1], b = v[0] - v[1];
  const float c = v[2] + v[3], d = v[2] - v[3];
  v[0] = (a + c) * kInvSqrt128;
  v[2] = (a - c) * kInvSqrt128;
  v[1] = (b + d) * kInvSqrt128;
  v[3] = (b - d) * kInvSqrt128;
}

RTC_INLINE float At(const rtc_half* v, u64 i) {
  return rtc_h_to_f(v[i]);
}

// Turns a tile's gate rows into the down input, given its up rows:
// Hn(su_down * silu(sv_gate * Hn(g)) * sv_up * Hn(u)).
RTC_INLINE void DownInput(const I4rExpertArgs& a, int tile,
                                          float g[4], float u[4]) {
  const int lane = threadIdx.x & (kWave - 1);
  Fwht128Wave(g);
  Fwht128Wave(u);
RTC_UNROLL
  for (int j = 0; j < 4; ++j) {
    const int i = tile * 128 + lane + 32 * j;
    g[j] = Silu(g[j] * At(a.sv_gate, i)) * u[j] * At(a.sv_up, i) *
           At(a.su_down, i);
  }
  Fwht128Wave(g);
}

// out = sv_down * Hn(sum of the token's weighted slot outputs) plus the gated
// shared expert, for one 128-row tile of a prompt pass.
RTC_INLINE void Combine(const I4rExpertArgs& a, int token,
                                        int tile) {
  const int lane = threadIdx.x & (kWave - 1);
  const f16* part = reinterpret_cast<const f16*>(a.down_part);
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (u32 e = 0; e < a.used; ++e) {
    const u64 sl = u64(token) * a.used + e;
    const f16* p = part + sl * a.hidden + tile * 128;
RTC_UNROLL
    for (int j = 0; j < 4; ++j)
      sum[j] = fmaf(a.weights[sl], static_cast<float>(p[lane + 32 * j]), sum[j]);
  }
  Fwht128Wave(sum);
  const float gate =
      Sigmoid(a.shared_gate[u64(token) * a.shared_gate_stride]);
  const u64 base = u64(token) * a.hidden + tile * 128;
RTC_UNROLL
  for (int j = 0; j < 4; ++j) {
    const int i = lane + 32 * j;
    const float v = fmaf(gate, At(a.shared_half, base + i),
                         sum[j] * At(a.sv_down, tile * 128 + i));
    if (a.out_half != nullptr)
      a.out_half[base + i] = rtc_f_to_h(v);
    else
      a.out[base + i] = v;
  }
}

// Decode batches of up to kMaxDecodeTokens tokens. A workgroup owns whole
// 128-row output tiles, so nothing passes through global memory between a dot
// product and the end of its launch: while weights stream, every read waits a
// microsecond or more behind them, whatever its size. For the same reason a
// workgroup requests all it needs besides weights before it uses any of it,
// and then keeps weights on the way: registers take the next row's part as
// soon as theirs is used.
constexpr int kMaxDecodeTokens = 8;
template<int NB>
constexpr int kMaxDecodeUsed = MaxDecodeUsed(NB);
template<int NB>
constexpr int kMaxDecodeSlots = kMaxDecodeTokens * kMaxDecodeUsed<NB>;

using rtc_half4 = Vec<f16, 4>;
using f32x4 = Vec<float, 4>;
// Registers that a loop can index: the compiler puts arrays into scratch.
using f32x8 = Vec<float, 8>;
using u32x8 = Vec<u32, 8>;

/// Uses of the values start here: the compiler must not wait for one before
/// it has issued the loads above.
template<class T>
RTC_INLINE void Loaded(T& v) {
  GOAT_KEEP(v);
}
template<class T, u64 N>
RTC_INLINE void Loaded(T (&v)[N]) {
RTC_UNROLL
  for (u64 i = 0; i < N; ++i)
    Loaded(v[i]);
}

/// Values 4 i .. 4 i + 3.
RTC_INLINE rtc_half4 Halves(const rtc_half* p, u64 i) {
  return reinterpret_cast<const rtc_half4*>(p)[i];
}
RTC_INLINE f32x4 Floats(const float* p, u64 i) {
  return reinterpret_cast<const f32x4*>(p)[i];
}
/// The two halves of a word.
RTC_INLINE float2 Unpack(u32 bits) {
  return rtc_h2_to_f2(rtc_h2_from_u32(bits));
}

// Fwht128Wave, stage for stage, for a wave whose lane l holds values 4 l ..
// 4 l + 3, one load or store.
RTC_INLINE void Fwht128Fours(float (&v)[4]) {
  // Values that are products are rounded before the first sums.
RTC_UNROLL
  for (int j = 0; j < 4; ++j)
    GOAT_KEEP(v[j]);
  const float a = v[0] + v[1], b = v[0] - v[1];
  const float c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
RTC_UNROLL
  for (int s = 1; s < kWave; s <<= 1)
RTC_UNROLL
    for (int j = 0; j < 4; ++j)
      v[j] = Butterfly(v[j], s);
  constexpr float kInvSqrt128 = 0.08838834764831845f;
RTC_UNROLL
  for (int j = 0; j < 4; ++j)
    v[j] *= kInvSqrt128;
}

/// Four consecutive inputs to shared memory, at [x0, x2, x1, x3]: each code pair
/// of a word meets one aligned half2.
RTC_INLINE void StageFours(f16* xs, const float (&v)[4]) {
  half2_t* p = reinterpret_cast<half2_t*>(xs);
  p[0] = half2_t{static_cast<f16>(v[0]), static_cast<f16>(v[2])};
  p[1] = half2_t{static_cast<f16>(v[1]), static_cast<f16>(v[3])};
}

/// Some of a batch's slots.
template<bool kWide>
struct SlotSets {
  using Set = u64;
};
template<>
struct SlotSets<true> {
  using Set = unsigned __int128;
};
template<int kSlots>
using SlotSet = typename SlotSets<(kSlots > 64)>::Set;

/// A number for each slot of a batch: lane l holds slot l's, 32 + l's, ..
template<int kSlots>
struct SlotValues {
  static constexpr int kPerLane = (kSlots + kWave - 1) / kWave;
  int v[kPerLane];
  /// Slot `slot`'s, in every lane.
  RTC_INLINE int At(int slot) const {
    int at = v[0];
RTC_UNROLL
    for (int i = 1; i < kPerLane; ++i) {
      // Read first: a choice between addresses would put v into scratch.
      const int other = v[i];
      at = slot < i * kWave ? at : other;
    }
    return ReadLane(at, slot & (kWave - 1));
  }
};

/// A walk through the distinct experts of a batch, in the order their first
/// slots come. All of it is uniform, and the same in every wave.
template<int kSlots>
struct ExpertWalk {
  using Set = SlotSet<kSlots>;
  Set left;                  // the slots whose experts are to come
  int slot = 0, expert = 0;  // the first slot of the expert
  Set slots = 0;             // all that selected it

  RTC_INLINE explicit ExpertWalk(int n_slots)
      : left(~Set{0} >> (8 * static_cast<int>(sizeof(Set)) - n_slots)) {}
  RTC_INLINE bool Next(const SlotValues<kSlots>& ids) {
    if (left == 0)
      return false;
    slot = LowestBit(left);
    expert = ids.At(slot);
    Set same = 0;
RTC_UNROLL
    for (int i = 0; i < SlotValues<kSlots>::kPerLane; ++i)
      same |= Set{Ballot(ids.v[i] == expert)} << i * kWave;
    slots = left & same;
    left ^= slots;
    return true;
  }
};

/// ids[slot] for every slot of a batch.
template<int kSlots>
RTC_INLINE SlotValues<kSlots> LoadIds(const i32* ids,
                                                      int n_slots) {
  const int lane = threadIdx.x & (kWave - 1);
  SlotValues<kSlots> values;
RTC_UNROLL
  for (int i = 0; i < SlotValues<kSlots>::kPerLane; ++i)
    values.v[i] = ids[min(i * kWave + lane, n_slots - 1)];
  return values;
}

/// Takes the lowest slot out of `slots`.
template<class Set>
RTC_INLINE int TakeSlot(Set& slots) {
  const int slot = LowestBit(slots);
  slots &= slots - 1;
  return slot;
}

/// Adds block b of a quarter row times each of `n` > 0 staged inputs to acc.
template<int NB, class Format>
RTC_INLINE void DotBlock(
    const typename Format::template Quarter<NB>& w, int b, int q,
    const typename Format::Operands& operands, const f16* xs,
    const float* sums, int n, f32x8& acc) {
  const typename Format::Open open(w, b, q, operands);
  int k = 0;
#pragma unroll 1
  do {
    const int i = k * NB + b;
    float sum = acc[k];
    sum = open.Dot(xs + i * 128, sums + i * 4, q, sum);
    acc[k] = sum;
  } while (++k < n);
}

// grid.x = slots * (ff / 128): per distinct expert and 128-row tile its gate
// rows, then its up rows, a pass of kGateUpThreads / 4 rows at a time;
// workgroups past the batch's distinct experts have nothing to do. A pass's
// rows come in one burst: 8 KiB in a row for each wave, which DRAM delivers up
// to a fifth faster than the same rows column by column.
// Shared memory: for each token its input, rotated, the input's sums, and its
// gate and up rows of the tile; then the tile's sign vectors.

#if KERNEL_KIND == 0
extern "C" __global__ __launch_bounds__(kGateUpThreads) void goat_gate_up_rtc(
    I4rExpertArgs a) {
  constexpr int NB = K_BLOCKS;
  using Format = Goat<K_TYPE>;
  constexpr int kWaves = kGateUpThreads / kWave;
  constexpr int kRows = kGateUpThreads / 4;
  constexpr int kPasses = 256 / kRows;
  constexpr int kBlocks = (NB + kWaves - 1) / kWaves;  // that a wave stages
  extern __shared__ __attribute__((aligned(16))) f16 xs[];
  float* const sums = reinterpret_cast<float*>(xs + a.n_tokens * NB * 128);
  float* const part = sums + a.n_tokens * NB * 4;
  rtc_half4* const signs = reinterpret_cast<rtc_half4*>(part + a.n_tokens * 256);
  using Row = typename Format::template Row<NB>;
  const int tid = threadIdx.x & (kGateUpThreads - 1), q = tid % 4;
  const int wave = Uniform(tid / kWave);
  const int lane = tid % kWave;
  const int tiles = a.ff / 128, tile = blockIdx.x % tiles;

  constexpr int kSlots = kMaxDecodeSlots<NB>;
  const int n_slots = a.n_tokens * a.used;
  const SlotValues<kSlots> ids = LoadIds<kSlots>(a.ids, n_slots);
  const auto block = [&](int c) { return min(wave + c * kWaves, NB - 1); };
  rtc_half4 su[kBlocks];
RTC_UNROLL
  for (int c = 0; c < kBlocks; ++c)
    su[c] = Halves(a.su_experts, block(c) * 32 + lane);
  rtc_half4 sg = Halves(a.sv_gate, tile * 32 + lane);
  rtc_half4 sv = Halves(a.sv_up, tile * 32 + lane);
  rtc_half4 sd = Halves(a.su_down, tile * 32 + lane);
  ExpertWalk<kSlots> walk(n_slots);
#pragma unroll 1
  for (int k = blockIdx.x / tiles; k >= 0; --k)
    if (!walk.Next(ids))
      return;
  const int n_mem = CountBits(walk.slots);
  // Four values of each of kBatch members, for each block.
  constexpr int kBatch = 4;
  u32x8 x[kBlocks];
  const u32 inverse = 65535u / a.used + 1;
  auto slots = walk.slots;
  const auto load_inputs = [&] {
RTC_UNROLL
    for (int i = 0; i < kBatch; ++i) {
      if (slots == 0)
        break;
      const u32 token = TakeSlot(slots) * inverse >> 16;
RTC_UNROLL
      for (int c = 0; c < kBlocks; ++c) {
        const uint2 v = reinterpret_cast<const uint2*>(
            a.x_half + static_cast<u64>(token) * a.hidden)[block(c) * 32 + lane];
        x[c][2 * i] = v.x;
        x[c][2 * i + 1] = v.y;
      }
    }
  };
  load_inputs();
  const u64 offset =
      static_cast<u64>(walk.expert) * Row::SlabBytes(a.ff);
  const u8* const gate =
      a.gate_table != nullptr ? a.gate_table[walk.expert] : a.gate + offset;
  const u8* const up =
      a.up_table != nullptr ? a.up_table[walk.expert] : a.up + offset;
  const auto row_of = [&](int pass) {
    return Row(pass * kRows < 128 ? gate : up, a.ff,
               tile * 128 + pass * kRows % 128 + tid / 4);
  };
  using Quarter = typename Format::template Quarter<NB>;
  Quarter w;
  w.Load(row_of(0), q);
  Loaded(su);
  Loaded(sg);
  Loaded(sv);
  Loaded(sd);
  Loaded(x);
  if (wave == 0) {
    signs[lane] = sg;
    signs[32 + lane] = sv;
    signs[64 + lane] = sd;
  }

#pragma unroll 1
  for (int first = 0;;) {
    const int end = min(first + kBatch, n_mem);
RTC_UNROLL
    for (int c = 0; c < kBlocks; ++c) {
      const int b = block(c);
#pragma unroll 1
      for (int i = first; i < end; ++i) {
        const float2 low = Unpack(x[c][2 * (i - first)]);
        const float2 high = Unpack(x[c][2 * (i - first) + 1]);
        float v[4] = {low.x * su[c].x, low.y * su[c].y, high.x * su[c].z,
                      high.y * su[c].w};
        Loaded(v);
        // The sum of 32 values of the transform is 32 / sqrt(128) times one of
        // the 4-point transform of its inputs 0, 32, 64 and 96.
        const float sum = Butterfly(Butterfly(v[0], 8), 16);
        if (lane % 8 == 0)
          sums[(i * NB + b) * 4 + lane / 8] = sum * 2.8284271247461903f;
        Fwht128Fours(v);
        StageFours(xs + (i * NB + b) * 128 + 4 * lane, v);
      }
    }
    first = end;
    if (first == n_mem)
      break;
    load_inputs();
    Loaded(x);
  }
  SyncShared();

  const typename Format::Operands operands;
#pragma unroll 1
  for (int pass = 0;;) {
    // Blocks and inputs are loops that index registers: unrolled, the kernel
    // would outgrow what a launch finds in the instruction cache, which starts
    // empty.
    f32x8 acc{};
#pragma unroll 1
    for (int first = 0;;) {
      const int end = min(first + Quarter::kPart, NB);
#pragma unroll 1
      for (int b = first; b < end; ++b)
        DotBlock<NB, Format>(w, b, q, operands, xs, sums, n_mem, acc);
      if (end == NB)
        break;
      first = end;
      w.NextPart();
    }
#pragma unroll 1
    for (int i = 0; i < n_mem; ++i) {
      const float sum = xor_sum<1, 4>(acc[i]);
      if (q == 0)
        part[i * 256 + pass * kRows + tid / 4] = sum;
    }
    if (++pass == kPasses)
      break;
    w.Load(row_of(pass), q);
  }
  SyncShared();

  // One wave per slot turns its gate and up rows into the down input, as
  // DownInput does.
  if (wave >= n_mem)
    return;
  slots = walk.slots;
  int slot = TakeSlot(slots);
#pragma unroll 1
  for (int i = 0; i < wave; ++i)
    slot = TakeSlot(slots);
  float g[4], u[4];
RTC_UNROLL
  for (int j = 0; j < 4; ++j) {
    g[j] = part[wave * 256 + 4 * lane + j];
    u[j] = part[wave * 256 + 128 + 4 * lane + j];
  }
  Fwht128Fours(g);
  Fwht128Fours(u);
  sg = signs[lane];
  sv = signs[32 + lane];
  sd = signs[64 + lane];
RTC_UNROLL
  for (int j = 0; j < 4; ++j)
    g[j] = Silu(g[j] * sg[j]) * u[j] * sv[j] * sd[j];
  Fwht128Fours(g);
  reinterpret_cast<f32x4*>(a.gate_part + static_cast<u64>(slot) *
                                             a.ff)[tile * 32 + lane] =
      f32x4{g[0], g[1], g[2], g[3]};
}
#endif

// grid.x = hidden / 128: a 128-row tile of every distinct expert, four lanes
// to a row, and with them the tile's output for every token. The slots' inputs
// are staged kDownGroup at a time, in the order their dot products come, while
// the group before is in use.
// Shared memory: two groups' inputs, those inputs' sums, and the tile of every
// slot.

#if KERNEL_KIND == 1
extern "C" __global__ __launch_bounds__(kDownThreads) void goat_down_rtc(
    I4rExpertArgs a) {
  constexpr int NB = K_BLOCKS;
  using Format = Goat<K_TYPE>;
  constexpr int kWaves = kDownThreads / kWave;
  constexpr int kGroup = kDownGroup;
  constexpr int kJobs = (kGroup * NB + kWaves - 1) / kWaves;
  extern __shared__ __attribute__((aligned(16))) f16 xs[];
  float* const sums = reinterpret_cast<float*>(xs + 2 * kGroup * NB * 128);
  float* const part = sums + 2 * kGroup * NB * 4;
  using Row = typename Format::template Row<NB>;
  const int tid = threadIdx.x & (kDownThreads - 1), q = tid % 4;
  const int wave = Uniform(tid / kWave);
  const int lane = tid % kWave;
  const int tile = blockIdx.x;
  constexpr int kUsed = kMaxDecodeUsed<NB>, kSlots = kMaxDecodeSlots<NB>;
  const int n_slots = a.n_tokens * a.used;

  // Besides the ids, what the end of the kernel reads: one wave per token.
  const SlotValues<kSlots> ids = LoadIds<kSlots>(a.ids, n_slots);
  ExpertWalk<kSlots> use(n_slots);
  const int token = min(wave, static_cast<int>(a.n_tokens) - 1);
  float weights[kUsed];
RTC_UNROLL
  for (int e = 0; e < kUsed; ++e)
    weights[e] =
        a.weights[token * a.used + min(e, static_cast<int>(a.used) - 1)];
  float gate = a.shared_gate[u64(token) * a.shared_gate_stride];
  rtc_half4 shared =
      Halves(a.shared_half + u64(token) * a.hidden, tile * 32 + lane);
  rtc_half4 sv = Halves(a.sv_down, tile * 32 + lane);

  // A wave stages the blocks wave, wave + kWaves, .. of a group's slots.
  struct Inputs {
    f32x4 x[kJobs];
  };
  const auto load_inputs = [&](u64 group) {
    Inputs in;
RTC_UNROLL
    for (int c = 0; c < kJobs; ++c) {
      const int job = min(wave + c * kWaves, kGroup * NB - 1);
      const int slot =
          static_cast<int>(group >> 8 * (job / NB)) & (kSlots > 64 ? 127 : 63);
      in.x[c] = Floats(a.gate_part, (slot * NB + job % NB) * 32 + lane);
    }
    return in;
  };
  const auto store_inputs = [&](int buffer, Inputs in) {
    Loaded(in.x);
RTC_UNROLL
    for (int c = 0; c < kJobs; ++c) {
      const int job =
          buffer * kGroup * NB + min(wave + c * kWaves, kGroup * NB - 1);
      const float v[4] = {in.x[c].x, in.x[c].y, in.x[c].z, in.x[c].w};
      StageFours(xs + job * 128 + 4 * lane, v);
      // The sum of 32 consecutive values, eight lanes', pair by pair.
      float pairs[2] = {v[0] + v[1], v[2] + v[3]};
      Loaded(pairs);
      float sum = pairs[0] + pairs[1];
      sum = xor_sum<1, 8>(sum);
      if (lane % 8 == 0)
        sums[4 * job + lane / 8] = sum;
    }
  };
  // The next group of slots in the order of the walk, a byte each. An expert's
  // are never split.
  ExpertWalk<kSlots> stage = use;
  const auto next_group = [&] {
    u64 group = 0;
    int size = 0;
#pragma unroll 1
    while (stage.left != 0) {
      ExpertWalk<kSlots> expert = stage;
      expert.Next(ids);
      if (size + CountBits(expert.slots) > kGroup)
        break;
      stage = expert;
#pragma unroll 1
      for (auto slots = expert.slots; slots != 0; ++size)
        group |= u64(TakeSlot(slots)) << 8 * size;
    }
    return group;
  };
  // Two groups are staged at first, and a third is on its way: before the
  // weights, or its first use would wait for them.
  Inputs in[2];
RTC_UNROLL
  for (Inputs& i : in)
    i = load_inputs(next_group());
  bool more = stage.left != 0;
  Inputs later = load_inputs(next_group());

  // Where the experts' matrices are: found by all lanes at once.
  const auto slab_of = [&](int expert) {
    return reinterpret_cast<u64>(
        a.down_table != nullptr ? a.down_table[expert]
                                : a.down + static_cast<u64>(expert) *
                                               Row::SlabBytes(a.hidden));
  };
  SlotValues<kSlots> slab_low, slab_high;
RTC_UNROLL
  for (int i = 0; i < SlotValues<kSlots>::kPerLane; ++i) {
    const u64 slab = slab_of(ids.v[i]);
    slab_low.v[i] = static_cast<int>(slab);
    slab_high.v[i] = static_cast<int>(slab >> 32);
  }
  const auto row_of = [&](ExpertWalk<kSlots>& walk) {
    // Past the last expert, whatever: a load that may not be made would have
    // others wait.
    if (!walk.Next(ids))
      return Row(a.shared_half);
    const u64 slab =
        u64{static_cast<u32>(slab_high.At(walk.slot))}
            << 32 |
        static_cast<u32>(slab_low.At(walk.slot));
    return Row(reinterpret_cast<const u8*>(slab), a.hidden,
               tile * 128 + tid / 4);
  };
  // Two experts' rows are on the way or in use; a block's registers take the
  // next one's as soon as they are free.
  constexpr int kAhead = 2;
  typename Format::template Quarter<NB> w[kAhead];
  ExpertWalk<kSlots> fetch = use;
RTC_UNROLL
  for (int k = 0; k < kAhead; ++k) {
    const Row row = row_of(fetch);
RTC_UNROLL
    for (int b = 0; b < NB; ++b)
      w[k].Replace(row, b, q);
  }
  Loaded(weights);
  Loaded(gate);
  Loaded(shared);
  Loaded(sv);
RTC_UNROLL
  for (int i = 0; i < 2; ++i)
    store_inputs(i, in[i]);
  SyncShared();

  const typename Format::Operands operands;
  int buffer = 0, at = 0;  // the next input
  while (use.left != 0) {
RTC_UNROLL
    for (int k = 0; k < kAhead; ++k) {
      // Past the last expert the registers hold nothing, and n is 0. Leaving
      // the loop here would give the compiler a way round the loads below.
      const int n = !use.Next(ids) ? 0 : CountBits(use.slots);
      if (at + n > kGroup) {
        // On to the next group, which is staged; the buffer of the one before
        // is free.
        SyncShared();
        buffer ^= 1;
        at = 0;
        if (more) {
          store_inputs(buffer ^ 1, later);
          more = stage.left != 0;
          if (more)
            later = load_inputs(next_group());
        }
      }
      const Row next = row_of(fetch);
      const int first = (buffer * kGroup + at) * NB;
      f32x8 acc{};
RTC_UNROLL
      for (int b = 0; b < NB; ++b) {
        w[k].Await(b);
        if (n > 0)
          DotBlock<NB, Format>(w[k], b, q, operands, xs + first * 128,
                               sums + first * 4, n, acc);
        w[k].Replace(next, b, q);
      }
      at += n;
      auto slots = use.slots;
#pragma unroll 1
      for (int i = 0; i < n; ++i) {
        const float sum = xor_sum<1, 4>(acc[i]);
        const int slot = TakeSlot(slots);
        if (q == 0)
          part[slot * 128 + tid / 4] = sum;
      }
    }
  }
  SyncShared();

  // out = sv_down * Hn(sum of the token's weighted slot outputs) plus the
  // gated shared expert, as Combine has it.
  if (wave >= static_cast<int>(a.n_tokens))
    return;
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
RTC_UNROLL
  for (int e = 0; e < kUsed; ++e)
    if (e < static_cast<int>(a.used))
RTC_UNROLL
      for (int j = 0; j < 4; ++j)
        sum[j] = fmaf(weights[e],
                      part[(token * a.used + e) * 128 + 4 * lane + j], sum[j]);
  Fwht128Fours(sum);
  gate = Sigmoid(gate);
  reinterpret_cast<f32x4*>(a.out +
                           u64(token) * a.hidden)[tile * 32 + lane] =
      f32x4{fmaf(gate, shared.x, sum[0] * sv[0]),
            fmaf(gate, shared.y, sum[1] * sv[1]),
            fmaf(gate, shared.z, sum[2] * sv[2]),
            fmaf(gate, shared.w, sum[3] * sv[3])};
}
#endif

// Prompt passes: the slots are grouped by expert on the device, and each
// tile of an expert's slots (64 tokens, 128 from 4,096-token passes) is a
// work item. A workgroup takes one item and 256 rows of the expert's matrix
// (for gate and up, 128 gate rows and the matching 128 up rows, so it also
// finishes them), decodes the codes to f16 in registers and multiplies on
// the matrix cores. Down writes each slot's output; CombineKernel then
// combines every token.

// A work item of kTok tokens. Inputs are staged kStage values at a time,
// double-buffered (half a block for 128-token items).
template<int kTok>
struct Tile {
  static constexpr int kGroups = kTok / 16;
  static constexpr int kStage = kTok == 64 ? 128 : 64;
  static constexpr int kStages = 128 / kStage;       // a block
  static constexpr int kPerToken = kThreads / kTok;  // staging threads
  struct Lds {
    f16 b[2][kTok][kStage + 8];
  };
};

// The two row tiles of a wave.
template<int NB, class Format>
struct Rows {
  const typename Format::template Row<NB> row[2 * kLaneRows];
  __device__ void Load(int b,
                       typename Format::Block (&w)[2 * kLaneRows]) const {
RTC_UNROLL
    for (int i = 0; i < 2 * kLaneRows; ++i)
      w[i].Load(row[i], b);
  }
};

/// The lane's share of values 16 part.. of the rows of a tile, given its blocks.
template<class Block>
RTC_INLINE WeightPart TileWeights(const Block* w, int q,
                                                  int part) {
#if RTC_ROCM
  return w->Weights(q, part);
#else
  WeightPart a;
  w[0].Weights(q, part, a.v[0], a.v[2]);
  w[1].Weights(q, part, a.v[1], a.v[3]);
  return a;
#endif
}

// One staged part of a 128-value block against the wave's two row tiles,
// for the item's filled 16-token groups (all of them with kFull).
template<int kTok, bool kFull, class Block>
RTC_INLINE void PromptStage(const typename Tile<kTok>::Lds& s,
                                            int buf,
                                            const Block (&w)[2 * kLaneRows],
                                            v8f (&acc)[2][kTok / 16],
                                            int n_groups, int stage) {
  using T = Tile<kTok>;
  const int lane = threadIdx.x & (kWave - 1);
RTC_UNROLL
  for (int kk = 0; kk < T::kStage / 16; ++kk) {
    const int part = T::kStages == 1 ? kk : stage * 4 + kk;
    const WeightPart a0 = TileWeights(w, kk & 3, part);
    const WeightPart a1 = TileWeights(w + kLaneRows, kk & 3, part);
RTC_UNROLL
    for (int j = 0; j < T::kGroups; ++j) {
      if (!kFull && j >= n_groups)
        break;
      const TokenPart b =
          LoadTokens(&s.b[buf][j * 16][kk * 16], T::kStage + 8, lane);
      MatrixMultiply(acc[0][j], a0, b);
      MatrixMultiply(acc[1][j], a1, b);
    }
  }
}

// Slot grouping: counts, offsets and a scatter. The order within an expert
// varies with the atomics; no slot's result depends on it.
#if KERNEL_KIND == 2
extern "C" __global__ __launch_bounds__(256) void goat_group_count_rtc(
    const i32* ids, int n_slots, i32* offsets) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_slots)
    atomicAdd(&offsets[ids[i] + 1], 1);
}
#endif

#if KERNEL_KIND == 3
extern "C" __global__ __launch_bounds__(256) void goat_group_scan_rtc(
    i32* offsets, i32* cursor, int n_experts, int tile, int2* items, i32* n_items) {
  if (threadIdx.x != 0)
    return;
  int run = 0, k = 0;
  for (int e = 0; e < n_experts; ++e) {
    cursor[e] = run;
    const int n = offsets[e + 1];
    for (int s = 0; s < n; s += tile)
      items[k++] = make_int2(e, run + s);
    run += n;
    offsets[e + 1] = run;
  }
  *n_items = k;
}
#endif

#if KERNEL_KIND == 4
extern "C" __global__ __launch_bounds__(256) void goat_group_scatter_rtc(
    const i32* ids, int n_slots, i32* cursor, i32* slots) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_slots)
    slots[atomicAdd(&cursor[ids[i]], 1)] = i;
}
#endif

// xr = Hn(su * x) per 128-value block, in f16: gate and up's input.
#if KERNEL_KIND == 5
extern "C" __global__ __launch_bounds__(256) void goat_rotate_input_rtc(
    I4rExpertArgs a, int total) {
  const int w = blockIdx.x * 8 + threadIdx.x / kWave;
  if (w >= total)
    return;
  const int lane = threadIdx.x & (kWave - 1);
  const int blocks = a.hidden / 128, b = w % blocks;
  const u64 base = u64(w) * 128;
  float v[4];
RTC_UNROLL
  for (int j = 0; j < 4; ++j)
    v[j] = At(a.x_half, base + lane + 32 * j) *
           At(a.su_experts, b * 128 + lane + 32 * j);
  Fwht128Wave(v);
RTC_UNROLL
  for (int j = 0; j < 4; ++j)
    a.xr[base + lane + 32 * j] = rtc_f_to_h(v[j]);
}
#endif

// The item, its first slot index and token count; false past the list.
struct Item {
  int expert, first, n_tok, n_groups;
  template<int kTok>
  __device__ bool Read(const I4rExpertArgs& a, int item) {
    if (item >= *a.group_n_items)
      return false;
    const int2 it = a.group_items[item];
    expert = it.x;
    first = it.y;
    n_tok = min(first + kTok, a.group_offsets[expert + 1]) - first;
    n_groups = Uniform((n_tok + 15) / 16);
    return true;
  }
};

// Runs the K walk: the next stage's input (and, for 64-token items, codes)
// is fetched while this stage multiplies.
template<int NB, int kTok, bool kFull, typename X, class Format, typename Fetch,
         typename Put>
RTC_INLINE void PromptWalk(typename Tile<kTok>::Lds& s,
                                           const Rows<NB, Format>& rows,
                                           v8f (&acc)[2][kTok / 16],
                                           int n_groups, Fetch fetch, Put put) {
  using T = Tile<kTok>;
RTC_UNROLL
  for (int i = 0; i < 2; ++i)
RTC_UNROLL
    for (int j = 0; j < T::kGroups; ++j)
      acc[i][j] = v8f{};
  typename Format::Block w[2 * kLaneRows], next[2 * kLaneRows];
  rows.Load(0, w);
  X x;
  fetch(0, x);
  put(0, x);
  __syncthreads();
  constexpr int kAll = NB * T::kStages;
#pragma unroll 1
  for (int g = 0; g < kAll; ++g) {
    const bool more = g + 1 < kAll;
    const int stage = g % T::kStages;
    if (more) {
      // 128-token items hold twice the accumulators: no code prefetch.
      if constexpr (kTok == 64)
        rows.Load(g + 1, next);
      fetch(g + 1, x);
    }
    PromptStage<kTok, kFull>(s, g & 1, w, acc, n_groups, stage);
    if (more) {
      put((g + 1) & 1, x);
      if constexpr (kTok == 64) {
RTC_UNROLL
        for (int i = 0; i < 2 * kLaneRows; ++i)
          w[i] = next[i];
      } else if (stage == T::kStages - 1) {
        rows.Load(g / T::kStages + 1, w);
      }
    }
    __syncthreads();
  }
}

// grid.x = (ff / 128) * items. 128-token items write the down input in f16.
#if KERNEL_KIND == 6
extern "C" __global__ __launch_bounds__(kThreads) void goat_gate_up_prompt_rtc(
    I4rExpertArgs a) {
  constexpr int NB = K_BLOCKS;
  using Format = Goat<K_TYPE>;
  constexpr int kTok = K_TOKENS;
  using T = Tile<kTok>;
  __shared__ __attribute__((aligned(16))) typename T::Lds s;
  const int tiles = a.ff / 128, tile = blockIdx.x % tiles;
  Item it;
  if (!it.Read<kTok>(a, blockIdx.x / tiles))
    return;
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
  // Wave w: row tiles 2w, 2w + 1 of 16 rows; rows 0-127 gate, 128-255 up.
  const auto expert_row = [&](int i) {
    const int r = (2 * wave + i / kLaneRows) * 16 + LaneRow(lane, i % kLaneRows);
    return typename Format::template Row<NB>(
        r < 128 ? a.gate : a.up, r < 128 ? a.gate_table : a.up_table, a.ff,
        it.expert, tile * 128 + (r & 127));
  };
#if RTC_ROCM
  const Rows<NB, Format> rows{{expert_row(0), expert_row(1)}};
#else
  const Rows<NB, Format> rows{
      {expert_row(0), expert_row(1), expert_row(2), expert_row(3)}};
#endif
  const int st = tid / T::kPerToken, c0 = (tid % T::kPerToken) * 32;
  const rtc_half* xr =
      st < it.n_tok
          ? a.xr + u64(a.group_slots[it.first + st] / a.used) * NB * 128
          : nullptr;
  v8f acc[2][T::kGroups];
  PromptWalk<NB, kTok, false, Array<u32x4, 4>>(
      s, rows, acc, it.n_groups,
      [&](int g, Array<u32x4, 4>& v) {
RTC_UNROLL
        for (int q = 0; q < 4; ++q)
          v[q] = xr != nullptr ? *reinterpret_cast<const u32x4*>(
                                     xr + g * T::kStage + c0 + 8 * q)
                               : u32x4{};
      },
      [&](int buf, const Array<u32x4, 4>& v) {
        GOAT_COPY(&s.b[buf][st][c0], v.data(), 64);
      });
  // The partials pass through LDS 32 tokens at a time (element k of lane l
  // is row 2k + l / 16 of its row tile, token l % 16), then one wave per
  // token finishes its 128-row tile as the decode finisher does.
  constexpr int kPart = 260;
  float (*xs)[kPart] = reinterpret_cast<float (*)[kPart]>(&s.b[0][0][0]);
#pragma unroll 1
  for (int part = 0; part * 32 < it.n_tok; ++part) {
    if (part > 0)
      __syncthreads();
RTC_UNROLL
    for (int i = 0; i < 2; ++i)
RTC_UNROLL
      for (int j = 0; j < T::kGroups; ++j) {
        if ((j >> 1) != part)
          continue;
RTC_UNROLL
        for (int k = 0; k < 8; ++k)
          xs[(j & 1) * 16 + SumOfToken(lane, k)]
            [(2 * wave + i) * 16 + SumOfRow(lane, k)] = acc[i][j][k];
      }
    __syncthreads();
#pragma unroll 1
    for (int t = wave; t < min(32, it.n_tok - 32 * part);
         t += kThreads / kWave) {
      float g[4], u[4];
RTC_UNROLL
      for (int j = 0; j < 4; ++j) {
        g[j] = xs[t][lane + 32 * j];
        u[j] = xs[t][128 + lane + 32 * j];
      }
      DownInput(a, tile, g, u);
      const u64 o =
          u64(a.group_slots[it.first + 32 * part + t]) * a.ff +
          tile * 128;
RTC_UNROLL
      for (int j = 0; j < 4; ++j) {
        if constexpr (kTok == 128)
          reinterpret_cast<f16*>(a.gate_part)[o + lane + 32 * j] =
              static_cast<f16>(g[j]);
        else
          a.gate_part[o + lane + 32 * j] = g[j];
      }
    }
  }
}
#endif

// Writes each slot's output in coalesced f16 rows.
template<int NB, class Format, int kTok, bool kFull>
RTC_INLINE void DownPromptBody(const I4rExpertArgs& a,
                                               typename Tile<kTok>::Lds& s,
                                               const Item& it, int tile) {
  using T = Tile<kTok>;
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
  const auto expert_row = [&](int i) {
    return typename Format::template Row<NB>(
        a.down, a.down_table, a.hidden, it.expert,
        tile * kTileRows + (2 * wave + i / kLaneRows) * 16 + LaneRow(lane, i % kLaneRows));
  };
#if RTC_ROCM
  const Rows<NB, Format> rows{{expert_row(0), expert_row(1)}};
#else
  const Rows<NB, Format> rows{
      {expert_row(0), expert_row(1), expert_row(2), expert_row(3)}};
#endif
  const int st = tid / T::kPerToken, c0 = (tid % T::kPerToken) * 32;
  const u64 din =
      st < it.n_tok ? u64(a.group_slots[it.first + st]) * NB * 128 + c0
                    : ~u64{0};
  v8f acc[2][T::kGroups];
  if constexpr (kTok == 128) {
    const auto* rows16 = reinterpret_cast<const f16*>(a.gate_part);
    PromptWalk<NB, kTok, kFull, Array<u32x4, 4>>(
        s, rows, acc, it.n_groups,
        [&](int g, Array<u32x4, 4>& v) {
RTC_UNROLL
          for (int q = 0; q < 4; ++q)
            v[q] = din != ~u64{0} ? reinterpret_cast<const u32x4*>(
                                                rows16 + din + g * T::kStage)[q]
                                          : u32x4{};
        },
        [&](int buf, const Array<u32x4, 4>& v) {
          GOAT_COPY(&s.b[buf][st][c0], v.data(), 64);
        });
  } else {
    PromptWalk<NB, kTok, kFull, Array<float4, 8>>(
        s, rows, acc, it.n_groups,
        [&](int g, Array<float4, 8>& v) {
RTC_UNROLL
          for (int q = 0; q < 8; ++q)
            v[q] = din != ~u64{0}
                       ? reinterpret_cast<const float4*>(a.gate_part + din +
                                                         g * T::kStage)[q]
                       : float4{};
        },
        [&](int buf, const Array<float4, 8>& v) {
          f16 h[32];
RTC_UNROLL
          for (int q = 0; q < 8; ++q) {
            h[4 * q] = static_cast<f16>(v[q].x);
            h[4 * q + 1] = static_cast<f16>(v[q].y);
            h[4 * q + 2] = static_cast<f16>(v[q].z);
            h[4 * q + 3] = static_cast<f16>(v[q].w);
          }
          GOAT_COPY(&s.b[buf][st][c0], h, 64);
        });
  }
  // The outputs pass through LDS 16 tokens at a time and leave as coalesced
  // f16 rows (after snailbrainx's qwen4-35b-strix-halo patch, MIT).
  constexpr int kPart = 260;
  float (*xs)[kPart] = reinterpret_cast<float (*)[kPart]>(&s.b[0][0][0]);
  auto* out = reinterpret_cast<half2_t*>(a.down_part);
#pragma unroll 1
  for (int grp = 0; grp < it.n_groups; ++grp) {
    if (grp > 0)
      __syncthreads();
RTC_UNROLL
    for (int i = 0; i < 2; ++i)
RTC_UNROLL
      for (int j = 0; j < T::kGroups; ++j) {
        if (j != grp)
          continue;
RTC_UNROLL
        for (int k = 0; k < 8; ++k)
          xs[SumOfToken(lane, k)]
            [(2 * wave + i) * 16 + SumOfRow(lane, k)] = acc[i][j][k];
      }
    __syncthreads();
#pragma unroll 1
    for (int t = wave; t < min(16, it.n_tok - 16 * grp);
         t += kThreads / kWave) {
      half2_t* p =
          out +
          (u64(a.group_slots[it.first + 16 * grp + t]) * a.hidden +
           tile * kTileRows) /
              2;
RTC_UNROLL
      for (int k = 0; k < 4; ++k) {
        const int c = 2 * (lane + 32 * k);
        p[lane + 32 * k] = half2_t{static_cast<f16>(xs[t][c]),
                                   static_cast<f16>(xs[t][c + 1])};
      }
    }
  }
}

// grid.x = (hidden / 256) * items.
#if KERNEL_KIND == 7
extern "C" __global__ __launch_bounds__(kThreads) void goat_down_prompt_rtc(
    I4rExpertArgs a) {
  constexpr int NB = K_BLOCKS;
  using Format = Goat<K_TYPE>;
  constexpr int kTok = K_TOKENS;
  __shared__ __attribute__((aligned(16))) typename Tile<kTok>::Lds s;
  const int tiles = a.hidden / kTileRows, tile = blockIdx.x % tiles;
  Item it;
  if (!it.Read<kTok>(a, blockIdx.x / tiles))
    return;
  // Full 128-token items skip the per-group checks.
  if constexpr (kTok == 128)
    if (it.n_tok == kTok)
      return DownPromptBody<NB, Format, kTok, true>(a, s, it, tile);
  DownPromptBody<NB, Format, kTok, false>(a, s, it, tile);
}
#endif

// One wave per (token, 128-row tile).
#if KERNEL_KIND == 8
extern "C" __global__ __launch_bounds__(256) void goat_combine_rtc(
    I4rExpertArgs a, int total) {
  const int w = blockIdx.x * 8 + threadIdx.x / kWave;
  if (w < total)
    Combine(a, w / (a.hidden / 128), w % (a.hidden / 128));
}
#endif

}  // namespace goat
