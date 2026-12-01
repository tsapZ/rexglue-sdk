/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <rex/cvar.h>
#include <rex/memory/utils.h>
#include <rex/platform.h>

REXCVAR_DEFINE_BOOL(writable_executable_memory, true, "Memory",
                    "Allow executable memory to be writable")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

#if REX_ARCH_ARM64
#include <arm_neon.h>
#endif

#include <algorithm>
#include <utility>

namespace rex {
namespace memory {

bool IsWritableExecutableMemoryPreferred() {
  return REXCVAR_GET(writable_executable_memory);
}

// TODO(benvanik): fancy AVX versions.
// https://github.com/gnuradio/volk/blob/master/kernels/volk/volk_16u_byteswap.h
// https://github.com/gnuradio/volk/blob/master/kernels/volk/volk_32u_byteswap.h
// https://github.com/gnuradio/volk/blob/master/kernels/volk/volk_64u_byteswap.h
// Original links:
// https://gnuradio.org/redmine/projects/gnuradio/repository/revisions/cb32b70b79f430456208a2cd521d028e0ece5d5b/entry/volk/kernels/volk/volk_16u_byteswap.h
// https://gnuradio.org/redmine/projects/gnuradio/repository/revisions/f2bc76cc65ffba51a141950f98e75364e49df874/entry/volk/kernels/volk/volk_32u_byteswap.h
// https://gnuradio.org/redmine/projects/gnuradio/repository/revisions/2c4c371885c31222362f70a1cd714415d1398021/entry/volk/kernels/volk/volk_64u_byteswap.h

void copy_128_aligned(void* dest, const void* src, size_t count) {
  std::memcpy(dest, src, count * 16);
}

#if REX_ARCH_AMD64

// This works around a GCC bug
// https://gcc.gnu.org/bugzilla/show_bug.cgi?id=100801
// TODO(Joel Linn): Remove this when fixed GCC versions are common place.
#if REX_COMPILER_GNUC
#define REX_WORKAROUND_CONSTANT_RETURN_IF(x) \
  if (__builtin_constant_p(x) && (x))        \
    return;
#else
#define REX_WORKAROUND_CONSTANT_RETURN_IF(x)
#endif

namespace {

// _mm_set_epi8 takes the bytes from the highest to the lowest. Byte-swaps each element in
// place: argument I is register byte 15 - I, which is byte (sizeof(T) - 1) - (15 - I) % sizeof(T)
// of element (15 - I) / sizeof(T).
template <size_t kSize, size_t... I>
__m128i CopyAndSwapShufmask(std::index_sequence<I...>) {
  return _mm_set_epi8(char((15 - I) / kSize * kSize + (kSize - 1) - (15 - I) % kSize)...);
}

// 16-byte registers swapped two at a time, then one register, then the scalar tail.
template <typename T, bool kAligned>
void copy_and_swap_ssse3(void* dest_ptr, const void* src_ptr, size_t count) {
  if constexpr (kAligned) {
    assert_zero(reinterpret_cast<uintptr_t>(dest_ptr) & 0xF);
    assert_zero(reinterpret_cast<uintptr_t>(src_ptr) & 0xF);
  }

  auto dest = reinterpret_cast<T*>(dest_ptr);
  auto src = reinterpret_cast<const T*>(src_ptr);
  // Elements per 16-byte register: 8, 4 and 2 for 16-, 32- and 64-bit elements.
  constexpr size_t kElems = 16 / sizeof(T);
  const __m128i shufmask = CopyAndSwapShufmask<sizeof(T)>(std::make_index_sequence<16>());

  auto load = [](const T* p) {
    if constexpr (kAligned) {
      return _mm_load_si128(reinterpret_cast<const __m128i*>(p));
    } else {
      return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    }
  };
  auto store = [](T* p, __m128i v) {
    if constexpr (kAligned) {
      _mm_store_si128(reinterpret_cast<__m128i*>(p), v);
    } else {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
    }
  };

  size_t i = 0;
  for (; i + 2 * kElems <= count; i += 2 * kElems) {
    __m128i in0 = load(&src[i]);
    __m128i in1 = load(&src[i + kElems]);
    store(&dest[i], _mm_shuffle_epi8(in0, shufmask));
    store(&dest[i + kElems], _mm_shuffle_epi8(in1, shufmask));
  }
  if (i + kElems <= count) {
    store(&dest[i], _mm_shuffle_epi8(load(&src[i]), shufmask));
    i += kElems;
  }
  REX_WORKAROUND_CONSTANT_RETURN_IF(count % kElems == 0);
  // Residual elements, through memcpy: the unaligned variants may get any address.
  for (; i < count; ++i) {
    memory::store_and_swap<T>(
        reinterpret_cast<uint8_t*>(dest_ptr) + i * sizeof(T),
        memory::load<T>(reinterpret_cast<const uint8_t*>(src_ptr) + i * sizeof(T)));
  }
}

}  // namespace

void copy_and_swap_16_aligned(void* dest, const void* src, size_t count) {
  copy_and_swap_ssse3<uint16_t, true>(dest, src, count);
}

void copy_and_swap_16_unaligned(void* dest, const void* src, size_t count) {
  copy_and_swap_ssse3<uint16_t, false>(dest, src, count);
}

void copy_and_swap_32_aligned(void* dest, const void* src, size_t count) {
  copy_and_swap_ssse3<uint32_t, true>(dest, src, count);
}

void copy_and_swap_32_unaligned(void* dest, const void* src, size_t count) {
  copy_and_swap_ssse3<uint32_t, false>(dest, src, count);
}

void copy_and_swap_64_aligned(void* dest, const void* src, size_t count) {
  copy_and_swap_ssse3<uint64_t, true>(dest, src, count);
}

void copy_and_swap_64_unaligned(void* dest, const void* src, size_t count) {
  copy_and_swap_ssse3<uint64_t, false>(dest, src, count);
}

void copy_and_swap_16_in_32_aligned(void* dest_ptr, const void* src_ptr, size_t count) {
  auto dest = reinterpret_cast<uint32_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint32_t*>(src_ptr);
  size_t i;
  for (i = 0; i + 4 <= count; i += 4) {
    __m128i input = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i]));
    __m128i output = _mm_or_si128(_mm_slli_epi32(input, 16), _mm_srli_epi32(input, 16));
    _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i]), output);
  }
  REX_WORKAROUND_CONSTANT_RETURN_IF(count % 4 == 0);
  for (; i < count; ++i) {  // handle residual elements
    dest[i] = (src[i] >> 16) | (src[i] << 16);
  }
}

void copy_and_swap_16_in_32_unaligned(void* dest_ptr, const void* src_ptr, size_t count) {
  auto dest = reinterpret_cast<uint32_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint32_t*>(src_ptr);
  size_t i;
  for (i = 0; i + 4 <= count; i += 4) {
    __m128i input = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i]));
    __m128i output = _mm_or_si128(_mm_slli_epi32(input, 16), _mm_srli_epi32(input, 16));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i]), output);
  }
  REX_WORKAROUND_CONSTANT_RETURN_IF(count % 4 == 0);
  for (; i < count; ++i) {  // residual elements, which may be unaligned
    const uint32_t value = load<uint32_t>(reinterpret_cast<const uint8_t*>(src_ptr) + i * 4);
    store<uint32_t>(reinterpret_cast<uint8_t*>(dest_ptr) + i * 4, (value >> 16) | (value << 16));
  }
}

#elif REX_ARCH_ARM64

// NEON vrev16q/vrev32q/vrev64q_u8 swap two 16-byte registers per iteration, then
// one register, then scalar elements for the tail.

namespace {

// Byte-swaps every element of B* src, two full registers (16 elements) per iteration.
template <typename B>
uint8x16_t ReverseNeon(uint8x16_t v) {
  if constexpr (sizeof(B) == 2) {
    return vrev16q_u8(v);
  } else if constexpr (sizeof(B) == 4) {
    return vrev32q_u8(v);
  } else {
    return vrev64q_u8(v);
  }
}

template <typename B>
void copy_and_swap_neon(void* dst_ptr, const void* src_ptr, size_t count) {
  constexpr size_t kElems = 16 / sizeof(B);
  auto dst = reinterpret_cast<uint8_t*>(dst_ptr);
  auto src = reinterpret_cast<const uint8_t*>(src_ptr);

  while (count >= 2 * kElems) {
    uint8x16_t d0 = ReverseNeon<B>(vld1q_u8(src));
    uint8x16_t d1 = ReverseNeon<B>(vld1q_u8(src + 16));
    vst1q_u8(dst, d0);
    vst1q_u8(dst + 16, d1);
    count -= 2 * kElems;
    dst += 32;
    src += 32;
  }

  if (count >= kElems) {
    vst1q_u8(dst, ReverseNeon<B>(vld1q_u8(src)));
    count -= kElems;
    dst += 16;
    src += 16;
  }

  while (count > 0) {
    store_and_swap<B>(dst, load<B>(src));

    count--;
    dst += sizeof(B);
    src += sizeof(B);
  }
}

}  // namespace

void copy_and_swap_16_aligned(void* dst, const void* src, size_t count) {
  copy_and_swap_16_unaligned(dst, src, count);
}

void copy_and_swap_16_unaligned(void* dst, const void* src, size_t count) {
  copy_and_swap_neon<uint16_t>(dst, src, count);
}

void copy_and_swap_32_aligned(void* dst, const void* src, size_t count) {
  copy_and_swap_32_unaligned(dst, src, count);
}

void copy_and_swap_32_unaligned(void* dst, const void* src, size_t count) {
  copy_and_swap_neon<uint32_t>(dst, src, count);
}

void copy_and_swap_64_aligned(void* dst, const void* src, size_t count) {
  copy_and_swap_64_unaligned(dst, src, count);
}

void copy_and_swap_64_unaligned(void* dst, const void* src, size_t count) {
  copy_and_swap_neon<uint64_t>(dst, src, count);
}

void copy_and_swap_16_in_32_aligned(void* dst, const void* src, size_t count) {
  return copy_and_swap_16_in_32_unaligned(dst, src, count);
}

void copy_and_swap_16_in_32_unaligned(void* dst_ptr, const void* src_ptr, size_t count) {
  auto dst = reinterpret_cast<uint8_t*>(dst_ptr);
  auto src = reinterpret_cast<const uint8_t*>(src_ptr);
  for (; count > 0; --count, dst += 4, src += 4) {
    const uint32_t value = load<uint32_t>(src);
    store<uint32_t>(dst, (value >> 16) | (value << 16));
  }
}

#else

// Generic routines.
namespace {

template <typename T>
void copy_and_swap_scalar(void* dest_ptr, const void* src_ptr, size_t count) {
  // Through memcpy: the unaligned variants may get any address.
  auto dest = reinterpret_cast<uint8_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint8_t*>(src_ptr);
  for (size_t i = 0; i < count; ++i) {
    store_and_swap<T>(dest + i * sizeof(T), load<T>(src + i * sizeof(T)));
  }
}

}  // namespace

void copy_and_swap_16_aligned(void* dest, const void* src, size_t count) {
  return copy_and_swap_16_unaligned(dest, src, count);
}

void copy_and_swap_16_unaligned(void* dest, const void* src, size_t count) {
  copy_and_swap_scalar<uint16_t>(dest, src, count);
}

void copy_and_swap_32_aligned(void* dest, const void* src, size_t count) {
  return copy_and_swap_32_unaligned(dest, src, count);
}

void copy_and_swap_32_unaligned(void* dest, const void* src, size_t count) {
  copy_and_swap_scalar<uint32_t>(dest, src, count);
}

void copy_and_swap_64_aligned(void* dest, const void* src, size_t count) {
  return copy_and_swap_64_unaligned(dest, src, count);
}

void copy_and_swap_64_unaligned(void* dest, const void* src, size_t count) {
  copy_and_swap_scalar<uint64_t>(dest, src, count);
}

void copy_and_swap_16_in_32_aligned(void* dest, const void* src, size_t count) {
  return copy_and_swap_16_in_32_unaligned(dest, src, count);
}

void copy_and_swap_16_in_32_unaligned(void* dst_ptr, const void* src_ptr, size_t count) {
  auto dst = reinterpret_cast<uint8_t*>(dst_ptr);
  auto src = reinterpret_cast<const uint8_t*>(src_ptr);
  for (; count > 0; --count, dst += 4, src += 4) {
    const uint32_t value = load<uint32_t>(src);
    store<uint32_t>(dst, (value >> 16) | (value << 16));
  }
}

#endif

}  // namespace memory
}  // namespace rex
