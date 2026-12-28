#pragma once
/**
 * One frame's draws as text, for reports about a wrong picture (Core of Light): what the game asked the GPU for,
 * the same for every backend, so a list from a player's PC can be laid beside one from another PC. Shader hashes,
 * registers and the textures' addresses, sizes and formats. No textures, vertices, constants or shader code.
 */

#include <cstdint>
#include <filesystem>
#include <string>

namespace rex::graphics {

class RegisterFile;
class Shader;

// Writes the next whole frame's list to `file`, once and shortly after; a second call before that replaces the first.
// Any thread. The settings gpu_draw_list and gpu_draw_list_file do the same from a script.
void RequestDrawList(std::filesystem::path file);
// For the GPU thread: whether there is a request, which it then has in `file`.
bool TakeDrawListRequest(std::filesystem::path& file);

// GPU command thread only.
class DrawList {
 public:
  bool running() const { return running_; }
  // At every swap: starts with the next frame when gpu_draw_list asks for one, writes the file after it.
  void Swap(uint32_t width, uint32_t height);
  // After the backend has had the draw (its shaders are analyzed then).
  void Draw(const RegisterFile& regs, const Shader* vertex_shader, const Shader* pixel_shader, uint32_t prim_type,
            uint32_t count, uint32_t index_base, uint32_t index_format, bool succeeded, bool left_out);

 private:
  void Write();

  bool running_ = false;
  uint32_t asked_ = 0;    // the last value of gpu_draw_list that was dealt with
  std::filesystem::path file_;  // where the running one goes
  uint32_t draws_ = 0;
  std::string text_;
  uint32_t registers_[64] = {};
  uint32_t fetches_[32][6] = {};
};

}  // namespace rex::graphics
