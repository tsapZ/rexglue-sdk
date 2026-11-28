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
void copy_and_swap_16_aligned(void* dest_ptr, const void* src_ptr, size_t count) {
  assert_zero(reinterpret_cast<uintptr_t>(dest_ptr) & 0xF);
  assert_zero(reinterpret_cast<uintptr_t>(src_ptr) & 0xF);

  auto dest = reinterpret_cast<uint16_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint16_t*>(src_ptr);
  size_t i = 0;
  if (count >= 8) {
    __m128i shufmask = _mm_set_epi8(0x0E, 0x0F, 0x0C, 0x0D, 0x0A, 0x0B, 0x08, 0x09, 0x06, 0x07,
                                    0x04, 0x05, 0x02, 0x03, 0x00, 0x01);
    for (; i + 16 <= count; i += 16) {
      __m128i in0 = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i]));
      __m128i in1 = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i + 8]));
      _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(in0, shufmask));
      _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i + 8]), _mm_shuffle_epi8(in1, shufmask));
    }
    if (i + 8 <= count) {
      __m128i input = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i]));
      _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(input, shufmask));
      i += 8;
    }
  }
  REX_WORKAROUND_CONSTANT_RETURN_IF(count % 8 == 0);
  for (; i < count; ++i) {  // handle residual elements
    dest[i] = byte_swap(src[i]);
  }
}

void copy_and_swap_16_unaligned(void* dest_ptr, const void* src_ptr, size_t count) {
  auto dest = reinterpret_cast<uint16_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint16_t*>(src_ptr);
  size_t i = 0;
  if (count >= 8) {
    __m128i shufmask = _mm_set_epi8(0x0E, 0x0F, 0x0C, 0x0D, 0x0A, 0x0B, 0x08, 0x09, 0x06, 0x07,
                                    0x04, 0x05, 0x02, 0x03, 0x00, 0x01);
    for (; i + 16 <= count; i += 16) {
      __m128i in0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i]));
      __m128i in1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i + 8]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(in0, shufmask));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i + 8]), _mm_shuffle_epi8(in1, shufmask));
    }
    if (i + 8 <= count) {
      __m128i input = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(input, shufmask));
      i += 8;
    }
  }
  REX_WORKAROUND_CONSTANT_RETURN_IF(count % 8 == 0);
  for (; i < count; ++i) {  // handle residual elements
    dest[i] = byte_swap(src[i]);
  }
}

void copy_and_swap_32_aligned(void* dest_ptr, const void* src_ptr, size_t count) {
  assert_zero(reinterpret_cast<uintptr_t>(dest_ptr) & 0xF);
  assert_zero(reinterpret_cast<uintptr_t>(src_ptr) & 0xF);

  auto dest = reinterpret_cast<uint32_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint32_t*>(src_ptr);
  size_t i = 0;
  if (count >= 4) {
    __m128i shufmask = _mm_set_epi8(0x0C, 0x0D, 0x0E, 0x0F, 0x08, 0x09, 0x0A, 0x0B, 0x04, 0x05,
                                    0x06, 0x07, 0x00, 0x01, 0x02, 0x03);
    for (; i + 8 <= count; i += 8) {
      __m128i in0 = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i]));
      __m128i in1 = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i + 4]));
      _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(in0, shufmask));
      _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i + 4]), _mm_shuffle_epi8(in1, shufmask));
    }
    if (i + 4 <= count) {
      __m128i input = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i]));
      _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(input, shufmask));
      i += 4;
    }
  }
  REX_WORKAROUND_CONSTANT_RETURN_IF(count % 4 == 0);
  for (; i < count; ++i) {  // handle residual elements
    dest[i] = byte_swap(src[i]);
  }
}

void copy_and_swap_32_unaligned(void* dest_ptr, const void* src_ptr, size_t count) {
  auto dest = reinterpret_cast<uint32_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint32_t*>(src_ptr);
  size_t i = 0;
  if (count >= 4) {
    __m128i shufmask = _mm_set_epi8(0x0C, 0x0D, 0x0E, 0x0F, 0x08, 0x09, 0x0A, 0x0B, 0x04, 0x05,
                                    0x06, 0x07, 0x00, 0x01, 0x02, 0x03);
    for (; i + 8 <= count; i += 8) {
      __m128i in0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i]));
      __m128i in1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i + 4]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(in0, shufmask));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i + 4]), _mm_shuffle_epi8(in1, shufmask));
    }
    if (i + 4 <= count) {
      __m128i input = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(input, shufmask));
      i += 4;
    }
  }
  REX_WORKAROUND_CONSTANT_RETURN_IF(count % 4 == 0);
  for (; i < count; ++i) {  // handle residual elements
    dest[i] = byte_swap(src[i]);
  }
}

void copy_and_swap_64_aligned(void* dest_ptr, const void* src_ptr, size_t count) {
  assert_zero(reinterpret_cast<uintptr_t>(dest_ptr) & 0xF);
  assert_zero(reinterpret_cast<uintptr_t>(src_ptr) & 0xF);

  auto dest = reinterpret_cast<uint64_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint64_t*>(src_ptr);
  size_t i = 0;
  if (count >= 2) {
    __m128i shufmask = _mm_set_epi8(0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x00, 0x01,
                                    0x02, 0x03, 0x04, 0x05, 0x06, 0x07);
    for (; i + 4 <= count; i += 4) {
      __m128i in0 = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i]));
      __m128i in1 = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i + 2]));
      _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(in0, shufmask));
      _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i + 2]), _mm_shuffle_epi8(in1, shufmask));
    }
    if (i + 2 <= count) {
      __m128i input = _mm_load_si128(reinterpret_cast<const __m128i*>(&src[i]));
      _mm_store_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(input, shufmask));
      i += 2;
    }
  }
  REX_WORKAROUND_CONSTANT_RETURN_IF(count % 2 == 0);
  for (; i < count; ++i) {  // handle residual elements
    dest[i] = byte_swap(src[i]);
  }
}

void copy_and_swap_64_unaligned(void* dest_ptr, const void* src_ptr, size_t count) {
  auto dest = reinterpret_cast<uint64_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint64_t*>(src_ptr);
  size_t i = 0;
  if (count >= 2) {
    __m128i shufmask = _mm_set_epi8(0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x00, 0x01,
                                    0x02, 0x03, 0x04, 0x05, 0x06, 0x07);
    for (; i + 4 <= count; i += 4) {
      __m128i in0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i]));
      __m128i in1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i + 2]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(in0, shufmask));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i + 2]), _mm_shuffle_epi8(in1, shufmask));
    }
    if (i + 2 <= count) {
      __m128i input = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&src[i]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&dest[i]), _mm_shuffle_epi8(input, shufmask));
      i += 2;
    }
  }
  REX_WORKAROUND_CONSTANT_RETURN_IF(count % 2 == 0);
  for (; i < count; ++i) {  // handle residual elements
    dest[i] = byte_swap(src[i]);
  }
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
  for (; i < count; ++i) {  // handle residual elements
    dest[i] = (src[i] >> 16) | (src[i] << 16);
  }
}

#elif REX_ARCH_ARM64

// NEON vrev16q/vrev32q/vrev64q_u8 swap two 16-byte registers per iteration, then
// one register, then scalar elements for the tail.

void copy_and_swap_16_aligned(void* dst_ptr, const void* src_ptr, size_t count) {
  copy_and_swap_16_unaligned(dst_ptr, src_ptr, count);
}

void copy_and_swap_16_unaligned(void* dst_ptr, const void* src_ptr, size_t count) {
  auto dst = reinterpret_cast<uint8_t*>(dst_ptr);
  auto src = reinterpret_cast<const uint8_t*>(src_ptr);

  while (count >= 16) {
    uint8x16_t d0 = vrev16q_u8(vld1q_u8(src));
    uint8x16_t d1 = vrev16q_u8(vld1q_u8(src + 16));
    vst1q_u8(dst, d0);
    vst1q_u8(dst + 16, d1);
    count -= 16;
    dst += 32;
    src += 32;
  }

  if (count >= 8) {
    vst1q_u8(dst, vrev16q_u8(vld1q_u8(src)));
    count -= 8;
    dst += 16;
    src += 16;
  }

  while (count > 0) {
    store_and_swap<uint16_t>(dst, load<uint16_t>(src));

    count--;
    dst += 2;
    src += 2;
  }
}

void copy_and_swap_32_aligned(void* dst, const void* src, size_t count) {
  copy_and_swap_32_unaligned(dst, src, count);
}

void copy_and_swap_32_unaligned(void* dst_ptr, const void* src_ptr, size_t count) {
  auto dst = reinterpret_cast<uint8_t*>(dst_ptr);
  auto src = reinterpret_cast<const uint8_t*>(src_ptr);

  while (count >= 8) {
    uint8x16_t d0 = vrev32q_u8(vld1q_u8(src));
    uint8x16_t d1 = vrev32q_u8(vld1q_u8(src + 16));
    vst1q_u8(dst, d0);
    vst1q_u8(dst + 16, d1);
    count -= 8;
    dst += 32;
    src += 32;
  }

  if (count >= 4) {
    vst1q_u8(dst, vrev32q_u8(vld1q_u8(src)));
    count -= 4;
    dst += 16;
    src += 16;
  }

  while (count > 0) {
    store_and_swap<uint32_t>(dst, load<uint32_t>(src));

    count--;
    dst += 4;
    src += 4;
  }
}

void copy_and_swap_64_aligned(void* dst, const void* src, size_t count) {
  copy_and_swap_64_unaligned(dst, src, count);
}

void copy_and_swap_64_unaligned(void* dst_ptr, const void* src_ptr, size_t count) {
  auto dst = reinterpret_cast<uint8_t*>(dst_ptr);
  auto src = reinterpret_cast<const uint8_t*>(src_ptr);

  while (count >= 4) {
    uint8x16_t d0 = vrev64q_u8(vld1q_u8(src));
    uint8x16_t d1 = vrev64q_u8(vld1q_u8(src + 16));
    vst1q_u8(dst, d0);
    vst1q_u8(dst + 16, d1);
    count -= 4;
    dst += 32;
    src += 32;
  }

  if (count >= 2) {
    vst1q_u8(dst, vrev64q_u8(vld1q_u8(src)));
    count -= 2;
    dst += 16;
    src += 16;
  }

  while (count > 0) {
    store_and_swap<uint64_t>(dst, load<uint64_t>(src));

    count--;
    dst += 8;
    src += 8;
  }
}

void copy_and_swap_16_in_32_aligned(void* dst, const void* src, size_t count) {
  return copy_and_swap_16_in_32_unaligned(dst, src, count);
}

void copy_and_swap_16_in_32_unaligned(void* dst_ptr, const void* src_ptr, size_t count) {
  auto dst = reinterpret_cast<uint16_t*>(dst_ptr);
  auto src = reinterpret_cast<const uint16_t*>(src_ptr);
  while (count > 0) {
    uint16_t word0 = *src++;
    uint16_t word1 = *src++;
    *dst++ = word1;
    *dst++ = word0;

    count--;
  }
}

#else

// Generic routines.
void copy_and_swap_16_aligned(void* dest, const void* src, size_t count) {
  return copy_and_swap_16_unaligned(dest, src, count);
}

void copy_and_swap_16_unaligned(void* dest_ptr, const void* src_ptr, size_t count) {
  auto dest = reinterpret_cast<uint16_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint16_t*>(src_ptr);
  for (size_t i = 0; i < count; ++i) {
    dest[i] = byte_swap(src[i]);
  }
}

void copy_and_swap_32_aligned(void* dest, const void* src, size_t count) {
  return copy_and_swap_32_unaligned(dest, src, count);
}

void copy_and_swap_32_unaligned(void* dest_ptr, const void* src_ptr, size_t count) {
  auto dest = reinterpret_cast<uint32_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint32_t*>(src_ptr);
  for (size_t i = 0; i < count; ++i) {
    dest[i] = byte_swap(src[i]);
  }
}

void copy_and_swap_64_aligned(void* dest, const void* src, size_t count) {
  return copy_and_swap_64_unaligned(dest, src, count);
}

void copy_and_swap_64_unaligned(void* dest_ptr, const void* src_ptr, size_t count) {
  auto dest = reinterpret_cast<uint64_t*>(dest_ptr);
  auto src = reinterpret_cast<const uint64_t*>(src_ptr);
  for (size_t i = 0; i < count; ++i) {
    dest[i] = byte_swap(src[i]);
  }
}

void copy_and_swap_16_in_32_aligned(void* dest, const void* src, size_t count) {
  return copy_and_swap_16_in_32_unaligned(dest, src, count);
}

void copy_and_swap_16_in_32_unaligned(void* dst_ptr, const void* src_ptr, size_t count) {
  auto dst = reinterpret_cast<uint16_t*>(dst_ptr);
  auto src = reinterpret_cast<const uint16_t*>(src_ptr);
  while (count > 0) {
    uint16_t word0 = *src++;
    uint16_t word1 = *src++;
    *dst++ = word1;
    *dst++ = word0;

    count--;
  }
}

#endif

}  // namespace memory
}  // namespace rex
