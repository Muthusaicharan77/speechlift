// WAV runner and timing: the native counterpart of speechlift/stream.py (render) and of the worker in
// speechlift/bench.py (--bench), with the same WAV contract, output and exit codes.
#include "stream.hpp"

#include <sched.h>
#include <sndfile.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using speechlift::kHop;
using speechlift::kSampleRate;
using speechlift::Stream;

namespace {

constexpr double kGainLimit = 12.0;
constexpr int kBlock = 100 * kHop;  // samples per read: 1 s, a multiple of the hop

constexpr const char* kHelp =
    R"(usage: speechlift_cpp --model FILE --input in.wav --output out.wav --gain-db G
       speechlift_cpp --bench --model FILE --input in.wav --output result.json
                      [--reps 3] [--warmup 100] [--profile-hops N]

Change the dialogue level of a mix: output = input + (10^(G/20) - 1) * separated dialogue.

  --model FILE      step graph (.onnx)
  --input FILE      mono 16 kHz WAV (PCM_16, PCM_24 or FLOAT)
  --output FILE     float32 WAV to write; with --bench, the JSON result
  --gain-db G       dialogue gain in dB, -12 to 12; 0 copies the decoded input
  --bench           time the separation of the input instead of writing audio
  --reps N          timed repetitions (default 3)
  --warmup N        untimed hops before each repetition (default 100)
  --profile-hops N  run N hops with ONNX Runtime profiling on and write its profile; no timing
  --help            show this text

Exit codes: 0 done, 1 runtime failure, 2 input or arguments outside the contract (nothing is written).
)";

// Input or arguments outside the contract (exit code 2).
struct ContractError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Options {
  std::string model, input, output;
  std::optional<double> gain_db;
  bool bench = false, help = false;
  std::optional<int> reps, warmup, profile_hops;
};

// ---------------------------------------------------------------- arguments

double parse_number(const std::string& flag, const std::string& text) {
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (text.empty() || *end != '\0') throw ContractError(flag + ": invalid number '" + text + "'");
  return value;
}

int parse_count(const std::string& flag, const std::string& text, int least) {
  const double value = parse_number(flag, text);
  if (!(value >= least && value <= 1e6) || value != std::floor(value)) {
    throw ContractError(flag + ": expected a whole number from " + std::to_string(least) + " to 1000000");
  }
  return static_cast<int>(value);
}

Options parse_arguments(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string flag = argv[i];
    if (flag == "--help" || flag == "-h") {
      o.help = true;
      return o;
    }
    if (flag == "--bench") {
      o.bench = true;
      continue;
    }
    std::string value;
    const auto equals = flag.find('=');
    const bool joined = equals != std::string::npos;
    if (joined) {
      value = flag.substr(equals + 1);
      flag.resize(equals);
    }
    const auto is = [&](const char* name) {
      if (flag != name) return false;
      if (!joined) {
        if (i + 1 >= argc) throw ContractError(flag + " needs a value");
        value = argv[++i];
      }
      return true;
    };
    if (is("--model")) o.model = value;
    else if (is("--input")) o.input = value;
    else if (is("--output")) o.output = value;
    else if (is("--gain-db")) o.gain_db = parse_number(flag, value);
    else if (is("--reps")) o.reps = parse_count(flag, value, 1);
    else if (is("--warmup")) o.warmup = parse_count(flag, value, 0);
    else if (is("--profile-hops")) o.profile_hops = parse_count(flag, value, 1);
    else throw ContractError("unknown argument " + flag);
  }
  if (o.model.empty() || o.input.empty() || o.output.empty()) {
    throw ContractError("--model, --input and --output are required (see --help)");
  }
  if (!o.bench && !o.gain_db) throw ContractError("--gain-db is required (see --help)");
  if (!o.bench && (o.reps || o.warmup || o.profile_hops)) {
    throw ContractError("--reps, --warmup and --profile-hops need --bench");
  }
  return o;
}

void check_options(const Options& o) {
  if (o.gain_db && !(std::fabs(*o.gain_db) <= kGainLimit)) {  // also rejects nan
    throw ContractError("gain " + std::to_string(*o.gain_db) + " dB outside [-12, 12]");
  }
  const fs::path out = o.output;
  if (fs::weakly_canonical(out) == fs::weakly_canonical(o.input)) {
    throw ContractError("output " + o.output + " is the input file");
  }
  if (!fs::is_directory(fs::absolute(out).parent_path())) {
    throw ContractError("the folder of output " + o.output + " does not exist");
  }
  if (fs::is_directory(out)) throw ContractError("output " + o.output + " is a folder");
  if (!fs::is_regular_file(o.model)) throw ContractError("model " + o.model + " not found");
}

// ---------------------------------------------------------------- WAV input

struct SndfileCloser {
  void operator()(SNDFILE* f) const { sf_close(f); }
};
using SoundFile = std::unique_ptr<SNDFILE, SndfileCloser>;

SoundFile open_input(const std::string& path, SF_INFO* info) {
  *info = SF_INFO{};
  SoundFile file(sf_open(path.c_str(), SFM_READ, info));
  if (!file) throw ContractError(path + ": cannot read WAV: " + sf_strerror(nullptr));
  return file;
}

// Calls use(samples, count) for every block of the input.
template <typename Use>
void for_each_block(SNDFILE* file, Use use) {
  std::vector<float> block(kBlock);
  while (const sf_count_t n = sf_readf_float(file, block.data(), kBlock)) use(block.data(), n);
}

// Checks the whole file against the WAV contract and returns its sample count.
sf_count_t validate_wav(const std::string& path) {
  SF_INFO info;
  const SoundFile file = open_input(path, &info);
  const int container = info.format & SF_FORMAT_TYPEMASK, subtype = info.format & SF_FORMAT_SUBMASK;
  if (container != SF_FORMAT_WAV && container != SF_FORMAT_WAVEX) {
    throw ContractError(path + ": not a WAV container");
  }
  if (subtype != SF_FORMAT_PCM_16 && subtype != SF_FORMAT_PCM_24 && subtype != SF_FORMAT_FLOAT) {
    throw ContractError(path + ": expected 16-bit PCM, 24-bit PCM or 32-bit float samples");
  }
  if (info.channels != 1) throw ContractError(path + ": " + std::to_string(info.channels) + " channels, expected mono");
  if (info.samplerate != kSampleRate) {
    throw ContractError(path + ": " + std::to_string(info.samplerate) + " Hz, expected 16000");
  }
  sf_count_t count = 0;
  for_each_block(file.get(), [&](const float* x, sf_count_t n) {
    const auto bad = std::find_if(x, x + n, [](float v) { return !std::isfinite(v); });
    if (bad != x + n) throw ContractError(path + ": nonfinite sample at index " + std::to_string(count + (bad - x)));
    count += n;
  });
  if (sf_error(file.get())) throw ContractError(path + ": cannot decode WAV: " + sf_strerror(file.get()));
  if (count == 0) throw ContractError(path + ": no samples");
  if (count != info.frames) {
    throw ContractError(path + ": header says " + std::to_string(info.frames) + " samples, decoded " +
                        std::to_string(count));
  }
  return count;
}

// ---------------------------------------------------------------- output

// A sibling temporary file that replaces the output on commit() and is removed otherwise.
class TemporaryFile {
 public:
  explicit TemporaryFile(const fs::path& target) : target_(target) {
    const fs::path absolute = fs::absolute(target);
    path_ = (absolute.parent_path() / ("." + absolute.filename().string() + ".XXXXXX.tmp")).string();
    fd_ = mkstemps(path_.data(), 4);
    if (fd_ < 0) throw std::runtime_error("cannot create a temporary file next to " + target.string());
  }
  ~TemporaryFile() {
    close(fd_);
    if (!committed_) unlink(path_.c_str());
  }
  TemporaryFile(const TemporaryFile&) = delete;
  TemporaryFile& operator=(const TemporaryFile&) = delete;

  int fd() const { return fd_; }
  const std::string& path() const { return path_; }
  void commit() {
    fs::rename(path_, target_);
    committed_ = true;
  }

 private:
  fs::path target_;
  std::string path_;
  int fd_ = -1;
  bool committed_ = false;
};

// A folder next to the target, removed with everything in it. ORT names its own profile file and leaves it
// behind when a session fails, so it gets one of these.
class TemporaryFolder {
 public:
  explicit TemporaryFolder(const fs::path& target) {
    const fs::path absolute = fs::absolute(target);
    path_ = (absolute.parent_path() / ("." + absolute.filename().string() + ".XXXXXX")).string();
    if (!mkdtemp(path_.data())) throw std::runtime_error("cannot create a temporary folder next to " + target.string());
  }
  ~TemporaryFolder() {
    std::error_code ignored;
    fs::remove_all(path_, ignored);
  }
  TemporaryFolder(const TemporaryFolder&) = delete;
  TemporaryFolder& operator=(const TemporaryFolder&) = delete;

  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

void write_samples(SNDFILE* file, const float* y, sf_count_t n) {
  if (sf_writef_float(file, y, n) != n) throw std::runtime_error(std::string("cannot write: ") + sf_strerror(file));
}

// Second pass: streams the checked input through the model in blocks.
void render(const Options& o, sf_count_t total) {
  SF_INFO info;
  const SoundFile in = open_input(o.input, &info);
  TemporaryFile temporary(o.output);
  SF_INFO format{};
  format.samplerate = kSampleRate;
  format.channels = 1;
  format.format = SF_FORMAT_WAV | SF_FORMAT_FLOAT;
  SoundFile out(sf_open_fd(temporary.fd(), SFM_WRITE, &format, SF_FALSE));
  if (!out) throw std::runtime_error(std::string("cannot write WAV: ") + sf_strerror(nullptr));

  sf_count_t written = 0;
  if (*o.gain_db == 0.0) {  // the decoded input, bit for bit
    for_each_block(in.get(), [&](const float* x, sf_count_t n) {
      write_samples(out.get(), x, n);
      written += n;
    });
  } else {
    Stream stream(o.model);
    const float gain = static_cast<float>(std::pow(10.0, *o.gain_db / 20.0) - 1.0);
    std::vector<float> previous(kHop), hop(kHop), dialogue(kHop);  // dialogue belongs to the previous hop
    const auto remix = [&] {
      for (int i = 0; i < kHop; ++i) dialogue[i] = previous[i] + gain * dialogue[i];
      const sf_count_t n = std::min<sf_count_t>(kHop, total - written);
      write_samples(out.get(), dialogue.data(), n);
      written += n;
    };
    for_each_block(in.get(), [&](const float* x, sf_count_t n) {
      for (sf_count_t i = 0; i < n; i += kHop) {
        const sf_count_t part = std::min<sf_count_t>(kHop, n - i);
        std::fill(std::copy(x + i, x + i + part, hop.begin()), hop.end(), 0.0f);
        if (stream.push(hop.data(), dialogue.data())) remix();
        std::swap(previous, hop);
      }
    });
    if (stream.finish(dialogue.data())) remix();
  }
  if (written != total) throw std::runtime_error("the input changed while it was read");
  if (sf_close(out.release()) != 0) throw std::runtime_error("cannot finish the output WAV");
  temporary.commit();
}

// ---------------------------------------------------------------- bench

std::optional<std::string> first_line(const std::string& path) {
  std::ifstream file(path);
  std::string line;
  if (!std::getline(file, line)) return std::nullopt;
  return line;
}

std::optional<double> temperature() {
  const auto line = first_line("/sys/class/thermal/thermal_zone0/temp");
  if (!line) return std::nullopt;
  return std::atoi(line->c_str()) / 1000.0;
}

// Current-state bits of `vcgencmd get_throttled` ("throttled=0x..."), if the tool exists.
std::optional<int> throttled() {
  const std::unique_ptr<FILE, int (*)(FILE*)> pipe(popen("vcgencmd get_throttled 2>/dev/null", "r"), pclose);
  unsigned bits = 0;
  if (!pipe || std::fscanf(pipe.get(), "throttled=%x", &bits) != 1) return std::nullopt;
  return static_cast<int>(bits & 0xF);
}

struct Ticks {
  int64_t busy = 0, total = 0;
};

// Busy and total jiffies of one CPU since boot.
std::optional<Ticks> core_ticks(int core) {
  std::ifstream file("/proc/stat");
  const std::string name = "cpu" + std::to_string(core);
  for (std::string line; std::getline(file, line);) {
    std::istringstream fields(line);
    std::string key;
    fields >> key;
    if (key != name) continue;
    std::array<int64_t, 8> v{};
    for (auto& field : v) fields >> field;
    const int64_t total = std::accumulate(v.begin(), v.end(), int64_t{0});
    return Ticks{total - v[3] - v[4], total};
  }
  return std::nullopt;
}

double own_cpu_seconds() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return u.ru_utime.tv_sec + u.ru_stime.tv_sec + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e6;
}

// Peak resident memory of this program, if the kernel reports it. Not getrusage: its ru_maxrss survives exec, so it would include
// the process that started the bench.
std::optional<int64_t> peak_rss_bytes() {
  std::ifstream file("/proc/self/status");
  for (std::string key; file >> key;) {
    int64_t kib = 0;
    if (key == "VmHWM:" && file >> kib) return kib * 1024;
    file.ignore(4096, '\n');
  }
  return std::nullopt;
}

std::vector<int> allowed_cores() {
  cpu_set_t set;
  CPU_ZERO(&set);
  sched_getaffinity(0, sizeof set, &set);
  std::vector<int> cores;
  for (int i = 0; i < CPU_SETSIZE; ++i) {
    if (CPU_ISSET(i, &set)) cores.push_back(i);
  }
  return cores;
}

// Linear interpolation between sorted values, like numpy.percentile.
double percentile(const std::vector<double>& sorted, double q) {
  const double at = q / 100 * (sorted.size() - 1);
  const size_t low = static_cast<size_t>(at);
  const size_t high = std::min(low + 1, sorted.size() - 1);
  return sorted[low] + (at - low) * (sorted[high] - sorted[low]);
}

// The whole checked input, zero-padded to full hops.
std::vector<float> read_hops(const std::string& path, sf_count_t total) {
  SF_INFO info;
  const SoundFile file = open_input(path, &info);
  std::vector<float> x;
  x.reserve(total + kHop);
  for_each_block(file.get(), [&](const float* block, sf_count_t n) { x.insert(x.end(), block, block + n); });
  x.resize((x.size() + kHop - 1) / kHop * kHop);
  return x;
}

template <typename T>
std::string json(const std::optional<T>& value) {
  if (!value) return "null";
  std::ostringstream s;
  s << std::setprecision(17) << *value;
  return s.str();
}

template <typename T>
std::string json(const std::vector<T>& values) {
  std::string s = "[";
  for (const T& v : values) s += (s.size() > 1 ? ", " : "") + json(std::optional<T>(v));
  return s + "]";
}

// One timing run with the fields of bench.run_timing: per repetition warm-up, reset, then every push and
// the closing flush are timed (DSP, graph and output copy; no WAV I/O or session start).
std::string time_stream(const Options& o, const std::vector<float>& x, double input_s) {
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
  const int reps = o.reps.value_or(3), warmup = o.warmup.value_or(100);
  const size_t hops = x.size() / kHop;
  const auto cores = allowed_cores();
  Stream stream(o.model);
  const auto governor = first_line("/sys/devices/system/cpu/cpu" + std::to_string(cores.at(0)) +
                                   "/cpufreq/scaling_governor");
  const auto temp_before = temperature();
  const auto throttled_before = throttled();

  std::vector<double> rtfs, hop_ms;
  hop_ms.reserve(reps * (hops + 1));
  std::vector<float> out(x.size() + kHop);
  double busy_s = 0, total_s = 0, own_s = 0;
  const double tick = 1.0 / sysconf(_SC_CLK_TCK);
  for (int rep = 0; rep < reps; ++rep) {
    stream.reset();
    for (int i = 0; i < warmup; ++i) stream.push(&x[i % hops * kHop], out.data());
    stream.reset();
    const auto ticks_before = core_ticks(cores[0]);
    const double own_before = own_cpu_seconds();
    const auto start = Clock::now();
    auto end = start;
    for (size_t i = 0; i <= hops; ++i) {
      const auto t = Clock::now();
      if (i < hops) stream.push(&x[i * kHop], &out[i * kHop]);
      else stream.finish(&out[i * kHop]);
      end = Clock::now();
      hop_ms.push_back(seconds(end - t) * 1e3);
    }
    const double own_after = own_cpu_seconds();
    const auto ticks_after = core_ticks(cores[0]);
    rtfs.push_back(seconds(end - start) / input_s);
    if (ticks_before && ticks_after) {
      busy_s += (ticks_after->busy - ticks_before->busy) * tick;
      total_s += (ticks_after->total - ticks_before->total) * tick;
      own_s += own_after - own_before;
    }
  }
  const auto temp_after = temperature();
  const auto throttled_after = throttled();

  std::sort(hop_ms.begin(), hop_ms.end());
  auto sorted_rtfs = rtfs;
  std::sort(sorted_rtfs.begin(), sorted_rtfs.end());
  const double p99 = percentile(hop_ms, 99);
  const bool real_time = sorted_rtfs.back() < 1.0 && p99 < 10.0;
  std::optional<double> load;  // of other processes on this core
  if (total_s > 0) load = std::max(0.0, (busy_s - own_s) / total_s);

  std::ostringstream s;
  s << std::setprecision(17) << "{\n"
    << "  \"rtfs\": " << json(rtfs) << ",\n"
    << "  \"rtf\": " << percentile(sorted_rtfs, 50) << ",\n"
    << "  \"p50\": " << percentile(hop_ms, 50) << ",\n"
    << "  \"p95\": " << percentile(hop_ms, 95) << ",\n"
    << "  \"p99\": " << p99 << ",\n"
    << "  \"hops_per_rep\": " << hops + 1 << ",\n"
    << "  \"input_s\": " << input_s << ",\n"
    << "  \"reps\": " << reps << ",\n"
    << "  \"warmup_hops\": " << warmup << ",\n"
    << "  \"bytes\": " << fs::file_size(o.model) << ",\n"
    << "  \"peak_rss\": " << json(peak_rss_bytes()) << ",\n"
    << "  \"governor\": " << (governor ? '"' + *governor + '"' : "null") << ",\n"
    << "  \"temp_c\": " << json(std::max(temp_before, temp_after)) << ",\n"
    << "  \"temp_c_before\": " << json(temp_before) << ",\n"
    << "  \"temp_c_after\": " << json(temp_after) << ",\n"
    << "  \"throttled_bits\": " << json(std::max(throttled_before, throttled_after)) << ",\n"
    << "  \"throttle_source\": " << (throttled_before || throttled_after ? "\"vcgencmd\"" : "\"temperature\"") << ",\n"
    << "  \"load\": " << json(load) << ",\n"
    << "  \"cores\": " << json(cores) << ",\n"
    << "  \"rt_pass\": " << (real_time ? "true" : "false") << "\n}\n";
  return s.str();
}

void bench(const Options& o, sf_count_t total) {
  const std::vector<float> x = read_hops(o.input, total);
  TemporaryFile temporary(o.output);
  if (o.profile_hops) {
    const TemporaryFolder folder(o.output);
    Stream stream(o.model, folder.path() + "/ort");
    std::vector<float> out(kHop);
    const size_t hops = std::min<size_t>(*o.profile_hops, x.size() / kHop);
    for (size_t i = 0; i < hops; ++i) stream.push(&x[i * kHop], out.data());
    fs::rename(stream.end_profiling(), temporary.path());
  } else {
    std::ofstream file(temporary.path());
    file << time_stream(o, x, static_cast<double>(total) / kSampleRate);
    file.close();
    if (!file) throw std::runtime_error("cannot write " + o.output);
  }
  temporary.commit();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = parse_arguments(argc, argv);
    if (o.help) {
      std::fputs(kHelp, stdout);
      return 0;
    }
    check_options(o);
    const sf_count_t total = validate_wav(o.input);
    if (o.bench) bench(o, total);
    else render(o, total);
    return 0;
  } catch (const ContractError& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
