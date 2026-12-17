#include "stream.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace speechlift {
namespace {

// Same session as stream.make_session: CPU, one thread, sequential, all graph optimizations.
Ort::SessionOptions session_options(const std::string& profile_prefix) {
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  options.SetExecutionMode(ORT_SEQUENTIAL);
  options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  if (!profile_prefix.empty()) options.EnableProfiling(profile_prefix.c_str());
  return options;
}

}  // namespace

Stream::Stream(const std::string& model, const std::string& profile_prefix)
    : env_(ORT_LOGGING_LEVEL_ERROR, "speechlift"),
      session_(env_, model.c_str(), session_options(profile_prefix)) {
  read_caches();
  bind_buffers();
  const double pi = std::acos(-1.0);
  for (int i = 0; i < kFft; ++i) {  // rounded to float like dsp.WINDOW
    window_[i] = static_cast<float>(std::sqrt(0.5 - 0.5 * std::cos(2 * pi * i / kFft)));
  }
  for (int i = 0; i < kHop; ++i) {
    norm_[i] = window_[i] * window_[i] + window_[i + kHop] * window_[i + kHop];
  }
  time_ = fftwf_alloc_real(kFft);
  spectrum_ = fftwf_alloc_complex(kBins);
  forward_ = fftwf_plan_dft_r2c_1d(kFft, time_, spectrum_, FFTW_ESTIMATE);
  inverse_ = fftwf_plan_dft_c2r_1d(kFft, spectrum_, time_, FFTW_ESTIMATE);
}

Stream::~Stream() {
  fftwf_destroy_plan(forward_);
  fftwf_destroy_plan(inverse_);
  fftwf_free(time_);
  fftwf_free(spectrum_);
}

void Stream::read_caches() {
  const auto names = session_.GetInputNames();
  const auto outputs = session_.GetOutputNames();
  const auto find = [](const std::vector<std::string>& list, const std::string& name) {
    const auto it = std::find(list.begin(), list.end(), name);
    if (it == list.end()) throw std::runtime_error("not a step graph: no tensor " + name);
    return static_cast<size_t>(it - list.begin());
  };
  find(names, "z");
  find(outputs, "mask");
  if (names.size() < 2 || names.size() != outputs.size()) {
    throw std::runtime_error("not a step graph: inputs z, c0.. and outputs mask, n0.. do not pair up");
  }
  input_names_ = {"z"};
  output_names_ = {"mask"};
  for (size_t k = 0; k + 1 < names.size(); ++k) {
    input_names_.push_back("c" + std::to_string(k));
    output_names_.push_back("n" + std::to_string(k));
    find(outputs, output_names_.back());
    const auto type = session_.GetInputTypeInfo(find(names, input_names_.back()));
    auto shape = type.GetTensorTypeAndShapeInfo().GetShape();
    for (const int64_t n : shape) {
      if (n <= 0) throw std::runtime_error("not a step graph: " + input_names_.back() + " has no fixed shape");
    }
    cache_shapes_.push_back(std::move(shape));
  }
  for (const auto& name : input_names_) inputs_c_.push_back(name.c_str());
  for (const auto& name : output_names_) outputs_c_.push_back(name.c_str());
}

void Stream::bind_buffers() {
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const std::array<int64_t, 4> frame_shape = {1, 1, kBins, 1};
  const auto frame = [&](std::array<float, kBins>& buffer) {
    return Ort::Value::CreateTensor<float>(memory, buffer.data(), buffer.size(), frame_shape.data(), 4);
  };
  const auto cache = [&](int side, size_t k) {
    const auto& shape = cache_shapes_[k];
    auto& buffer = caches_[side][k];
    return Ort::Value::CreateTensor<float>(memory, buffer.data(), buffer.size(), shape.data(), shape.size());
  };
  for (auto& side : caches_) {
    for (const auto& shape : cache_shapes_) {
      size_t size = 1;
      for (const int64_t n : shape) size *= static_cast<size_t>(n);
      side.emplace_back(size, 0.0f);
    }
  }
  for (int side = 0; side < 2; ++side) {
    inputs_[side].push_back(frame(z_));
    outputs_[side].push_back(frame(mask_));
    for (size_t k = 0; k < cache_shapes_.size(); ++k) {
      inputs_[side].push_back(cache(side, k));
      outputs_[side].push_back(cache(1 - side, k));
    }
  }
}

void Stream::reset() {
  frame_.fill(0.0f);
  tail_.fill(0.0);
  for (auto& side : caches_) {
    for (auto& cache : side) std::fill(cache.begin(), cache.end(), 0.0f);
  }
  side_ = 0;
  started_ = false;
}

bool Stream::push(const float* hop, float* out) {
  std::copy(frame_.begin() + kHop, frame_.end(), frame_.begin());
  std::copy(hop, hop + kHop, frame_.begin() + kHop);
  for (int i = 0; i < kFft; ++i) time_[i] = static_cast<float>(frame_[i] * window_[i]);
  fftwf_execute(forward_);
  for (int i = 0; i < kBins; ++i) z_[i] = std::log1p(std::hypot(spectrum_[i][0], spectrum_[i][1]));

  session_.Run(Ort::RunOptions{nullptr}, inputs_c_.data(), inputs_[side_].data(), inputs_c_.size(),
               outputs_c_.data(), outputs_[side_].data(), outputs_c_.size());
  side_ = 1 - side_;

  for (int i = 0; i < kBins; ++i) {
    spectrum_[i][0] *= mask_[i];
    spectrum_[i][1] *= mask_[i];
  }
  fftwf_execute(inverse_);  // unnormalized: divide by kFft
  const bool ready = started_;  // the first half of the first frame is the virtual hop before sample 0
  for (int i = 0; i < kHop; ++i) {
    if (ready) out[i] = static_cast<float>((tail_[i] + time_[i] * window_[i] / kFft) / norm_[i]);
    tail_[i] = time_[i + kHop] * window_[i + kHop] / kFft;
  }
  started_ = true;
  return ready;
}

bool Stream::finish(float* out) {
  if (!started_) return false;
  const std::array<float, kHop> zeros{};
  return push(zeros.data(), out);
}

std::string Stream::end_profiling() {
  Ort::AllocatorWithDefaultOptions allocator;
  return session_.EndProfilingAllocated(allocator).get();
}

}  // namespace speechlift
