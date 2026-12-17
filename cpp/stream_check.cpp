// Checks of Stream that the WAV runner cannot show, run by tests/test_cpp.py: stream_check MODEL
#include "stream.hpp"

#include <cstdio>
#include <exception>
#include <random>
#include <vector>

using speechlift::kHop;
using speechlift::Stream;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  failures += !ok;
}

std::vector<float> noise(int hops, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 0.3f);
  std::vector<float> x(static_cast<size_t>(hops) * kHop);
  for (float& v : x) v = normal(rng);
  return x;
}

std::vector<float> separate(Stream& stream, const std::vector<float>& x) {
  std::vector<float> y(x.size() + kHop);
  size_t n = 0;
  for (size_t i = 0; i < x.size(); i += kHop) n += stream.push(&x[i], &y[n]) ? kHop : 0;
  n += stream.finish(&y[n]) ? kHop : 0;
  y.resize(n);
  return y;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) {
    std::fprintf(stderr, "usage: stream_check MODEL\n");
    return 2;
  }
  const auto a = noise(151, 1), b = noise(100, 2);  // odd hop count: the caches end on the other side
  Stream fresh(argv[1]), used(argv[1]);
  std::vector<float> block(kHop);
  check(!fresh.finish(block.data()), "finish before any push gives nothing");
  check(!fresh.push(a.data(), block.data()), "the first hop gives nothing");
  check(fresh.push(a.data(), block.data()), "the second hop gives a block");
  fresh.reset();

  const auto want = separate(fresh, b);
  check(want.size() == b.size(), "as many samples out as in");
  separate(used, a);
  check(separate(used, b) != want, "history changes the next clip without a reset");
  used.reset();
  separate(used, a);
  used.reset();
  check(separate(used, b) == want, "after a reset the clip renders as in a fresh session");
  return failures ? 1 : 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
