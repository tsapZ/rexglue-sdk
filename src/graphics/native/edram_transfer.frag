#version 450
// Copies EDRAM tiles from the render target that last owned them into an aliasing target of
// another format, sample count or pitch, reinterpreting the guest EDRAM bits like the hardware.
// One fragment per destination sample. Variants: SRC_MS / DST_MS (multisampled source /
// destination), SRC_DEPTH (depth /
// stencil source, else color), SRC_UINT (f16 color source read as raw uint bits from a scratch
// image), OUT_COLOR / OUT_COLOR_UINT / OUT_DEPTH / OUT_STENCILBIT, STENCIL_EXPORT (with
// OUT_DEPTH: the shader writes stencil; without it stencil comes from 8 OUT_STENCILBIT passes).
// OUT_COLOR_UINT writes raw uint bits into a f16 destination's scratch image.
//
// Ported from the Xenos backend's transfer shaders (render_target_cache.cpp GetTransferShader)
// for the native host formats, with native 2x MSAA (host sample 1 is the guest's top sample).
#if defined(OUT_DEPTH) && defined(STENCIL_EXPORT)
#extension GL_ARB_shader_stencil_export : require
#endif

layout(push_constant) uniform Transfer {
  vec4 rect;          // Vertex stage: destination rectangle, host pixels.
  vec2 target_size;   // Vertex stage: destination extent.
  // Destination pitch in tiles [0, 10), source pitch in tiles [10, 20), signed
  // destination base - source base in tiles [20, 32).
  uint address;
  // Source format [0, 4), destination format [4, 8), source MSAA log2 [8, 10),
  // destination MSAA log2 [10, 12), resolution scale x [12, 16) and y [16, 20).
  uint formats;
  uint stencil_mask;  // OUT_STENCILBIT: the stencil bit of this pass.
  uint tile_mask;     // EDRAM tile count - 1.
  // OUT_DEPTH: bit 0 set when dest_depth_before holds the destination's depth from before the
  // transfer.
  uint flags;
} pc;

// Format codes (GetEdramTransferFormat).
const uint kRgba8 = 0u, kRgb10A2 = 1u, kRg16f = 2u, kRgba16f = 3u, kR32f = 4u;
const uint kD24S8 = 8u, kD24FS8 = 9u;

#ifdef SRC_DEPTH
#ifdef SRC_MS
layout(set = 0, binding = 0) uniform sampler2DMS source_depth;
layout(set = 0, binding = 1) uniform usampler2DMS source_stencil;
#else
layout(set = 0, binding = 0) uniform sampler2D source_depth;
layout(set = 0, binding = 1) uniform usampler2D source_stencil;
#endif
#else
#ifdef SRC_UINT
// The f16 source copied to a UINT scratch image, so its bits survive: reading it as floats lets
// lavapipe canonicalize NaNs and RADV quiet signalling NaNs.
#ifdef SRC_MS
layout(set = 0, binding = 0) uniform usampler2DMS source_color;
#else
layout(set = 0, binding = 0) uniform usampler2D source_color;
#endif
#else
#ifdef SRC_MS
layout(set = 0, binding = 0) uniform sampler2DMS source_color;
#else
layout(set = 0, binding = 0) uniform sampler2D source_color;
#endif
#endif
#endif

#ifdef OUT_COLOR
layout(location = 0) out vec4 out_color;
#endif
#ifdef OUT_COLOR_UINT
// Raw bits into the f16 destination's UINT scratch image: writing floats into RG16F / RGBA16F
// lets RADV turn any NaN into 0xFE00.
layout(location = 0) out uvec4 out_color;
#endif

#ifdef OUT_DEPTH
// The destination's host depth before the transfer, to keep where the guest value is unchanged.
#ifdef DST_MS
layout(set = 0, binding = 2) uniform sampler2DMS dest_depth_before;
#else
layout(set = 0, binding = 2) uniform sampler2D dest_depth_before;
#endif
#endif

uint UnormEncode(float value, float scale) { return uint(value * scale + 0.5); }

// D24S8 depth: unorm24, round to nearest even.
uint D24Encode(float depth) { return uint(roundEven(clamp(depth, 0.0, 1.0) * 16777215.0)); }
float D24Decode(uint d24) { return float(d24 + (d24 >> 23)) * (1.0 / 16777216.0); }

// D24FS8 depth: guest 20e4 float in [0, 2), stored halved in the host image.
uint D24FEncode(float host_depth) {
  uint f = floatBitsToUint(max(host_depth, 0.0));
  if (f >= 0x3F800000u) {
    return 0xFFFFFFu;  // Guest 2.0 or more saturates (the Xenos encoder would wrap to 0).
  }
  uint denormal = ((f & 0x7FFFFFu) | 0x800000u) >> min(112u - (f >> 23), 24u);
  uint normal = f - (111u << 23);
  uint b = f < 0x38000000u ? denormal : normal;
  b += 3u + ((b >> 3) & 1u);
  return (b >> 3) & 0xFFFFFFu;
}
float D24FDecode(uint d24) {
  uint e = bitfieldExtract(d24, 20, 4);
  uint m = bitfieldExtract(d24, 0, 20);
  if (e == 0u) {
    if (m == 0u) {
      return 0.0;
    }
    uint msb = uint(findMSB(m));
    e = msb - 19u;
    m = (m << (20u - msb)) & 0xFFFFFu;
  }
  return uintBitsToFloat(bitfieldInsert(m, e + 111u, 20, 8) << 3);
}

uint DepthEncode(uint format, float host_depth) {
  return format == kD24FS8 ? D24FEncode(host_depth) : D24Encode(host_depth);
}
float DepthDecode(uint format, uint d24) {
  return format == kD24FS8 ? D24FDecode(d24) : D24Decode(d24);
}

// One 32-bit guest EDRAM word of a 32bpp color texel (the low half of a 64bpp one).
uint PackColor(uint format, vec4 c) {
  switch (format) {
    case kRgb10A2:
      return UnormEncode(c.r, 1023.0) | (UnormEncode(c.g, 1023.0) << 10) |
             (UnormEncode(c.b, 1023.0) << 20) | (UnormEncode(c.a, 3.0) << 30);
    case kRg16f:
    case kRgba16f:
      return packHalf2x16(c.rg);
    case kR32f:
      return floatBitsToUint(c.r);
    default:
      return UnormEncode(c.r, 255.0) | (UnormEncode(c.g, 255.0) << 8) |
             (UnormEncode(c.b, 255.0) << 16) | (UnormEncode(c.a, 255.0) << 24);
  }
}

vec4 UnpackColor(uint format, uint word) {
  switch (format) {
    case kRgb10A2:
      return vec4(float(bitfieldExtract(word, 0, 10)) * (1.0 / 1023.0),
                  float(bitfieldExtract(word, 10, 10)) * (1.0 / 1023.0),
                  float(bitfieldExtract(word, 20, 10)) * (1.0 / 1023.0),
                  float(bitfieldExtract(word, 30, 2)) * (1.0 / 3.0));
    case kRg16f:
      return vec4(unpackHalf2x16(word), 0.0, 0.0);
    case kR32f:
      return vec4(uintBitsToFloat(word), 0.0, 0.0, 0.0);
    default:
      return vec4(bitfieldExtract(word, 0, 8), bitfieldExtract(word, 8, 8),
                  bitfieldExtract(word, 16, 8), bitfieldExtract(word, 24, 8)) *
             (1.0 / 255.0);
  }
}

#ifdef SRC_DEPTH
uint LoadSourceWord(ivec2 pixel, uint s, uint format) {
#ifdef SRC_MS
  float depth = texelFetch(source_depth, pixel, int(s)).r;
  uint stencil = texelFetch(source_stencil, pixel, int(s)).r;
#else
  float depth = texelFetch(source_depth, pixel, 0).r;
  uint stencil = texelFetch(source_stencil, pixel, 0).r;
#endif
  return (stencil & 0xFFu) | (DepthEncode(format, depth) << 8);
}
#else
#ifdef SRC_UINT
uvec4 LoadSourceColor(ivec2 pixel, uint s) {
#ifdef SRC_MS
  return texelFetch(source_color, pixel, int(s));
#else
  return texelFetch(source_color, pixel, 0);
#endif
}
#else
vec4 LoadSourceColor(ivec2 pixel, uint s) {
#ifdef SRC_MS
  return texelFetch(source_color, pixel, int(s));
#else
  return texelFetch(source_color, pixel, 0);
#endif
}
#endif
#endif

void main() {
  const uint dst_pitch = bitfieldExtract(pc.address, 0, 10);
  const uint src_pitch = bitfieldExtract(pc.address, 10, 10);
  const int src_to_dst = bitfieldExtract(int(pc.address), 20, 12);
  const uint src_format = bitfieldExtract(pc.formats, 0, 4);
  const uint dst_format = bitfieldExtract(pc.formats, 4, 4);
  const uint src_msaa = bitfieldExtract(pc.formats, 8, 2);
  const uint dst_msaa = bitfieldExtract(pc.formats, 10, 2);
  const uint tile_w = 80u * bitfieldExtract(pc.formats, 12, 4);
  const uint tile_h = 16u * bitfieldExtract(pc.formats, 16, 4);
  const bool src64 = src_format == kRgba16f;
#ifdef OUT_COLOR
  const bool dst64 = dst_format == kRgba16f;
  const bool dst_is_color = true;
#elif defined(OUT_COLOR_UINT)
  const bool dst64 = dst_format == kRgba16f;
  const bool dst_is_color = true;
#else
  const bool dst64 = false;
  const bool dst_is_color = false;
#endif
#ifdef SRC_DEPTH
  const bool src_is_color = false;
#else
  const bool src_is_color = true;
#endif

  // Destination pixel -> tile and position in the tile.
  const uvec2 dp = uvec2(gl_FragCoord.xy);
  const uint dst_tile_w = tile_w >> (uint(dst64) + uint(dst_msaa >= 2u));
  const uint dst_tile_h = tile_h >> uint(dst_msaa >= 1u);
  uint dx = dp.x % dst_tile_w;
  uint dy = dp.y % dst_tile_h;
  const uint dst_tile = dst_pitch * (dp.y / dst_tile_h) + dp.x / dst_tile_w;
#ifdef DST_MS
  // Multisampled destinations run per sample (sampleRateShading).
  const uint ds = uint(gl_SampleID);
#else
  const uint ds = 0u;
#endif

  // Destination (pixel, sample) -> source (pixel, sample) within the tile.
  uint ss = ds, sx = dx, sy = dy, half_select = 0u;
  if (!src64 && dst64) {
    if (src_msaa == 2u) {
      if (dst_msaa == 2u) {
        ss = ds & 2u;
        sx = (dx << 1) | (ds & 1u);
      } else if (dst_msaa == 1u) {
        ss = (ds ^ 1u) << 1;
      } else {
        ss = (dy & 1u) << 1;
        sy = dy >> 1;
      }
    } else {
      sx = dst_msaa == 2u ? ((dx << 2) | ((ds & 1u) << 1)) : (dx << 1);
    }
  } else if (src64 && !dst64) {
    if (dst_msaa == 2u) {
      if (src_msaa == 2u) {
        ss = (ds & ~1u) | (dx & 1u);
        sx = dx >> 1;
      }
      half_select = ds & 1u;
    } else {
      if (src_msaa == 2u) {
        ss = (dx >> 1) & 1u;
        if (dst_msaa == 1u) {
          ss |= ((ds ^ 1u) & 1u) << 1;
        } else {
          ss |= (dy & 1u) << 1;
          sy = dy >> 1;
        }
        sx = dx >> 2;
      } else {
        sx = dx >> 1;
      }
      half_select = dx & 1u;
    }
  } else if (src_msaa != dst_msaa) {
    if (src_msaa == 2u) {
      if (dst_msaa == 1u) {
        ss = (dx & 1u) | ((ds ^ 1u) << 1);
        sx = dx >> 1;
      } else {
        ss = (dx & 1u) | ((dy & 1u) << 1);
        sx = dx >> 1;
        sy = dy >> 1;
      }
    } else if (dst_msaa == 2u) {
      sx = (dx << 1) | (ds & 1u);
    }
  }
  if (src_msaa < 2u && src_msaa != dst_msaa) {
    if (dst_msaa == 2u) {
      if (src_msaa == 1u) {
        ss = (ds >> 1) ^ 1u;
      } else {
        sy = (dy << 1) | ((ds >> 1) & 1u);
      }
    } else if (src_msaa == 1u) {
      ss = (dy & 1u) ^ 1u;
      sy = dy >> 1;
    } else {
      sy = (dy << 1) | ((ds ^ 1u) & 1u);
    }
  }
  // Depth tiles keep the two 40-sample halves of each row swapped compared with color.
  const uint src_dwords_log2 = uint(src_msaa >= 2u) + uint(src64);
  if (src_is_color != dst_is_color) {
    const uint half_row = tile_w >> (1u + src_dwords_log2);
    sx = sx < half_row ? sx + half_row : sx - half_row;
  }
  const uint src_tile = uint(int(dst_tile) + src_to_dst) & pc.tile_mask;
  const uint src_tile_w = tile_w >> src_dwords_log2;
  const uint src_tile_h = tile_h >> uint(src_msaa >= 1u);
  const ivec2 src_pixel = ivec2(src_tile_w * (src_tile % src_pitch) + sx,
                                src_tile_h * (src_tile / src_pitch) + sy);

  // Source -> guest EDRAM word(s).
#ifdef SRC_DEPTH
  const uint word0 = LoadSourceWord(src_pixel, ss, src_format);
  uint word1 = 0u;
  if (dst64) {
    // Two depth samples or pixels make one 64bpp destination sample.
    word1 = src_msaa == 2u ? LoadSourceWord(src_pixel, ss | 1u, src_format)
                           : LoadSourceWord(ivec2(src_pixel.x | 1, src_pixel.y), ss, src_format);
  }
#else
#ifdef SRC_UINT
  // Raw f16 bits from the UINT scratch image: the two halves of word0 are the low/high half.
  const uvec4 c0 = LoadSourceColor(src_pixel, ss);
  uint word0 = c0.r | (c0.g << 16);
  uint word1 = 0u;
  if (src64) {
    const uint high = c0.b | (c0.a << 16);
    if (dst64) {
      word1 = high;
    } else if (half_select != 0u) {
      word0 = high;
    }
  } else if (dst64) {
    // Two 32bpp source samples or pixels make one 64bpp destination sample.
    const uvec4 c1 = src_msaa == 2u ? LoadSourceColor(src_pixel, ss | 1u)
                                    : LoadSourceColor(ivec2(src_pixel.x | 1, src_pixel.y), ss);
    word1 = c1.r | (c1.g << 16);
  }
#else
  const vec4 c0 = LoadSourceColor(src_pixel, ss);
  uint word0 = PackColor(src_format, c0);
  uint word1 = 0u;
  if (src64) {
    const uint high = packHalf2x16(c0.ba);
    if (dst64) {
      word1 = high;
    } else if (half_select != 0u) {
      word0 = high;
    }
  } else if (dst64) {
    // Two 32bpp source samples or pixels make one 64bpp destination sample.
    const vec4 c1 = src_msaa == 2u ? LoadSourceColor(src_pixel, ss | 1u)
                                   : LoadSourceColor(ivec2(src_pixel.x | 1, src_pixel.y), ss);
    word1 = PackColor(src_format, c1);
  }
#endif
#endif

#ifdef OUT_COLOR
  if (dst64) {
    out_color = vec4(unpackHalf2x16(word0), unpackHalf2x16(word1));
  } else {
    out_color = UnpackColor(dst_format, word0);
  }
#endif
#ifdef OUT_COLOR_UINT
  // RGBA16F takes four halves; RG16F takes two (the extra output components are ignored).
  if (dst64) {
    out_color = uvec4(word0 & 0xFFFFu, word0 >> 16, word1 & 0xFFFFu, word1 >> 16);
  } else {
    out_color = uvec4(word0 & 0xFFFFu, word0 >> 16, 0u, 0u);
  }
#endif
#ifdef OUT_DEPTH
  float depth = DepthDecode(dst_format, word0 >> 8);
  uint guest_depth = word0 >> 8;
#ifdef SRC_DEPTH
  if (src_format == dst_format) {
#ifdef SRC_MS
    depth = texelFetch(source_depth, src_pixel, int(ss)).r;
#else
    depth = texelFetch(source_depth, src_pixel, 0).r;
#endif
    guest_depth = DepthEncode(dst_format, depth);
  }
#endif
  // Host depth is more precise than the 24 guest bits. Where the guest value is the one the
  // destination already held (for example after a round trip through a color target that did not
  // draw there), keep the destination's own host depth so depth-equal passes still match.
  if ((pc.flags & 1u) != 0u) {
#ifdef DST_MS
    const float before = texelFetch(dest_depth_before, ivec2(dp), int(ds)).r;
#else
    const float before = texelFetch(dest_depth_before, ivec2(dp), 0).r;
#endif
    if (DepthEncode(dst_format, before) == guest_depth) {
      depth = before;
    }
  }
  gl_FragDepth = depth;
#ifdef STENCIL_EXPORT
  gl_FragStencilRefARB = int(word0 & 0xFFu);
#endif
#endif
#ifdef OUT_STENCILBIT
  // REPLACE with reference 0xFF and write mask stencil_mask sets this bit; fragments without it
  // keep the bit cleared before the passes.
  if ((word0 & pc.stencil_mask) == 0u) {
    discard;
  }
#endif
}
