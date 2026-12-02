#version 450
// A destination rectangle of an EDRAM transfer (edram_transfer.frag) as two triangles.
layout(push_constant) uniform Transfer {
  vec4 rect;  // x0, y0, x1, y1 in destination host pixels.
  vec2 target_size;
} pc;

void main() {
  // Vertices 0-5: (x0, y0) (x0, y1) (x1, y0) (x1, y0) (x0, y1) (x1, y1).
  const uint corner = (0x2Cu >> (gl_VertexIndex & 7)) & 1u;  // x: 0 0 1 1 0 1
  const uint row = (0x32u >> (gl_VertexIndex & 7)) & 1u;     // y: 0 1 0 0 1 1
  const vec2 pixel = vec2(corner != 0u ? pc.rect.z : pc.rect.x, row != 0u ? pc.rect.w : pc.rect.y);
  gl_Position = vec4(pixel / pc.target_size * 2.0 - 1.0, 0.0, 1.0);
}
