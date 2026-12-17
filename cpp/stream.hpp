// Streaming dialogue separator: the native counterpart of speechlift/stream.py.
#pragma once

#include <fftw3.h>
#include <onnxruntime_cxx_api.h>

#include <array>
#include <string>
#include <vector>

namespace speechlift {

constexpr int kSampleRate = 16000;
constexpr int kHop = 160;
constexpr int kFft = 320;
constexpr int kBins = kFft / 2 + 1;

// 320-point real FFT, hop 160, sqrt periodic Hann both ways, first frame starting at sample -160.
// Output sample n belongs to input sample n and is ready after 320 input samples, then every 160.
class Stream {
 public:
  // Opens a step graph (z, c0..cK -> mask, n0..nK, history of any fixed shape); throws std::exception if it
  // is not one.
  // A profile prefix turns on ORT profiling (see end_profiling).
  explicit Stream(const std::string& model, const std::string& profile_prefix = "");
  ~Stream();
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  // Takes kHop samples. False for the first hop after a reset; otherwise out holds the kHop dialogue
  // samples that belong to the previous hop.
  bool push(const float* hop, float* out);
  // Pushes the closing zero hop: the dialogue of the last hop. False if nothing was pushed.
  bool finish(float* out);
  // Forgets all history: input hop, overlap tail, graph caches.
  void reset();

  // Writes the ORT profile and returns its file name.
  std::string end_profiling();

 private:
  void read_caches();
  void bind_buffers();

  Ort::Env env_;
  Ort::Session session_{nullptr};
  std::vector<std::vector<int64_t>> cache_shapes_;
  std::vector<std::string> input_names_, output_names_;
  std::vector<const char*> inputs_c_, outputs_c_;

  // Graph buffers are allocated once. The caches exist twice: side_ is read and 1 - side_ written,
  // then they swap. inputs_[s] and outputs_[s] are the bound tensors for side s.
  std::array<float, kBins> z_{}, mask_{};
  std::array<std::vector<std::vector<float>>, 2> caches_;
  std::array<std::vector<Ort::Value>, 2> inputs_, outputs_;
  int side_ = 0;

  std::array<double, kFft> window_{};
  std::array<double, kHop> norm_{};  // summed squared window over one hop
  std::array<float, kFft> frame_{};
  std::array<double, kHop> tail_{};
  bool started_ = false;

  float* time_ = nullptr;  // FFTW buffers and plans, reused for every hop
  fftwf_complex* spectrum_ = nullptr;
  fftwf_plan forward_ = nullptr, inverse_ = nullptr;
};

}  // namespace speechlift
