#version 450

// The 16- and 32-bit float targets are rendered through an integer view of the
// same image: the packed depth-stencil word is usually a NaN pattern, and
// drivers may canonicalize NaNs written through a float attachment. RGBA8 and
// RGB10A2 unorm targets keep the float path, which is exact.
#if defined(CLEAR_UINT_RG16F) || defined(CLEAR_UINT_R32F)
layout(location = 0) out uvec4 out_color;
#else
layout(location = 0) out vec4 out_color;
#endif
layout(push_constant) uniform ClearInfo {
  uint stencil;
  uint format;
} info;

void main() {
  uint depth24 = uint(roundEven(clamp(gl_FragCoord.z, 0.0, 1.0) * 16777215.0));
  uint word = (depth24 << 8u) | (info.stencil & 0xFFu);
#if defined(CLEAR_UINT_RG16F)
  // The R16G16_UINT view's texel is the two 16-bit halves of the word.
  out_color = uvec4(word & 0xFFFFu, word >> 16u, 0u, 0u);
#elif defined(CLEAR_UINT_R32F)
  // The R32_UINT view's texel is the whole word.
  out_color = uvec4(word, 0u, 0u, 0u);
#else
  if (info.format == 1u) {
    out_color = vec4(float(word & 1023u) / 1023.0,
                     float((word >> 10u) & 1023u) / 1023.0,
                     float((word >> 20u) & 1023u) / 1023.0,
                     float(word >> 30u) / 3.0);
  } else if (info.format == 2u) {
    out_color = vec4(unpackHalf2x16(word), 0.0, 0.0);
  } else if (info.format == 3u) {
    out_color = vec4(uintBitsToFloat(word), 0.0, 0.0, 0.0);
  } else {
    out_color = vec4(float(word & 255u) / 255.0,
                     float((word >> 8u) & 255u) / 255.0,
                     float((word >> 16u) & 255u) / 255.0,
                     float(word >> 24u) / 255.0);
  }
#endif
}
