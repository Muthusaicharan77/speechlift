// Link smoke: ONNX Runtime SDK, single-precision FFTW and libsndfile.
#include <fftw3.h>
#include <sndfile.h>

#include <cstdio>

#include <onnxruntime_cxx_api.h>

int main() {
  std::printf("%s\n", OrtGetApiBase()->GetVersionString());
  return 0;
}
