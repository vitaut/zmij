// Parsing benchmarks for https://github.com/vitaut/zmij/, comparing zmij::read
// with fast_float, std::from_chars and strtod.
//
// Each parser gets a number either as an exact span or as the rest of a buffer
// that holds all numbers separated by commas, as when reading JSON or CSV.
// Data sets:
//  - random: shortest representations of random finite doubles;
//  - uniform: shortest representations of uniform doubles in [0, 1);
//  - each file given on the command line, one number per line, named after the
//    file without its extension, e.g. canada for canada.txt.
//
// Usage: read-benchmark [file ...] [--benchmark_...]
// Pass --benchmark_enable_random_interleaving=true to interleave the runs.
//
// fast_float is included if fast_float/fast_float.h is on the include path.
//
// Copyright (c) 2025 - present, Victor Zverovich
// Distributed under the MIT license (see LICENSE).

#include <benchmark/benchmark.h>
#include <errno.h>   // errno, ERANGE
#include <stdint.h>  // uint64_t
#include <stdio.h>   // fprintf
#include <stdlib.h>  // strtod
#include <string.h>  // memcmp, memcpy, strncmp, strrchr

#include <charconv>  // std::from_chars
#include <cmath>     // std::isfinite
#include <deque>
#include <fstream>
#include <random>  // std::mt19937_64
#include <stdexcept>
#include <string>
#include <vector>

#include "zmij.h"

// libc++ has std::from_chars for double since version 20 without defining
// __cpp_lib_to_chars.
#if defined(__cpp_lib_to_chars) || \
    (defined(_LIBCPP_VERSION) && _LIBCPP_VERSION >= 200000)
#  define USE_FROM_CHARS 1
#else
#  define USE_FROM_CHARS 0
#endif

#if defined(__has_include)
#  if __has_include("fast_float/fast_float.h")
#    include "fast_float/fast_float.h"
#    define USE_FAST_FLOAT 1
#  endif
#endif
#ifndef USE_FAST_FLOAT
#  define USE_FAST_FLOAT 0
#endif

namespace {

struct span {
  const char* first;
  const char* last;
};

// Numbers in one buffer, separated by commas.
struct dataset {
  std::string name;
  std::string buffer;
  size_t volume = 0;  // Total length of the numbers.
  std::vector<span> exact;
  std::vector<span> in_buffer;  // From each number to the end of the buffer.
};

// A deque, so that adding a dataset doesn't move the spans' buffers.
std::deque<dataset> datasets;

void add_dataset(std::string name, const std::vector<std::string>& values) {
  if (values.empty()) throw std::runtime_error("no values in " + name);
  dataset& d = datasets.emplace_back();
  d.name = std::move(name);
  std::vector<size_t> offsets;
  for (const auto& s : values) {
    d.volume += s.size();
    offsets.push_back(d.buffer.size());
    d.buffer += s;
    d.buffer += ',';
  }
  const char* end = d.buffer.data() + d.buffer.size();
  for (size_t i = 0; i < values.size(); ++i) {
    const char* first = d.buffer.data() + offsets[i];
    d.exact.push_back({first, first + values[i].size()});
    d.in_buffer.push_back({first, end});
  }
}

// Shortest representations of random finite doubles and of uniform doubles in
// [0, 1), as written by zmij::write.
void add_generated_datasets() {
  constexpr int count = 200000;
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> dist(0, 1);
  std::vector<std::string> random, uniform;
  char buffer[zmij::double_buffer_size];
  for (int i = 0; i < count; ++i) {
    double value = 0;
    do {
      uint64_t bits = rng();
      memcpy(&value, &bits, sizeof(value));
    } while (!std::isfinite(value));
    random.emplace_back(buffer, zmij::write(buffer, sizeof(buffer), value).out);
    value = dist(rng);
    uniform.emplace_back(buffer,
                         zmij::write(buffer, sizeof(buffer), value).out);
  }
  add_dataset("random", random);
  add_dataset("uniform", uniform);
}

auto load(const char* filename) -> std::vector<std::string> {
  std::ifstream file(filename);
  if (!file) throw std::runtime_error(std::string("can't open ") + filename);
  std::vector<std::string> result;
  for (std::string line; std::getline(file, line);) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
      line.pop_back();
    if (!line.empty()) result.push_back(line);
  }
  return result;
}

// Returns the file name without its directory and extension.
auto dataset_name(const char* filename) -> std::string {
  const char* slash = strrchr(filename, '/');
  std::string name = slash ? slash + 1 : filename;
  return name.substr(0, name.rfind('.'));
}

// Returns a pointer past the parsed characters, or `first` on an error.
using parse_fun = auto (*)(const char*, const char*, double&) -> const char*;

#if USE_FAST_FLOAT
auto read_fast_float(const char* first, const char* last, double& value)
    -> const char* {
  auto r = fast_float::from_chars(first, last, value);
  return r.ec == std::errc() ? r.ptr : first;
}
#endif

#if USE_FROM_CHARS
auto read_from_chars(const char* first, const char* last, double& value)
    -> const char* {
  auto r = std::from_chars(first, last, value);
  return r.ec == std::errc() ? r.ptr : first;
}
#endif

// Range errors are reported in errno, which only the validation checks.
auto read_strtod(const char* first, const char*, double& value) -> const char* {
  char* end = nullptr;
  value = strtod(first, &end);
  return end;
}

struct parser {
  const char* name;
  parse_fun parse;
  void (*run)(benchmark::State&, const dataset*, bool);
};

template <parse_fun parse>
void benchmark_read(benchmark::State& state, const dataset* d, bool in_buffer) {
  const std::vector<span>& input = in_buffer ? d->in_buffer : d->exact;
  for (auto _ : state) {
    for (const span& s : input) {
      double value = 0;
      const char* end = parse(s.first, s.last, value);
      benchmark::DoNotOptimize(value);
      benchmark::DoNotOptimize(end);
    }
  }
  state.SetItemsProcessed(int64_t(state.iterations()) * int64_t(input.size()));
  state.SetBytesProcessed(int64_t(state.iterations()) * int64_t(d->volume));
  state.counters["Time/value"] = benchmark::Counter(
      double(input.size()), benchmark::Counter::kIsIterationInvariantRate |
                                benchmark::Counter::kInvert);
}

template <parse_fun parse>
constexpr auto make_parser(const char* name) -> parser {
  return {name, parse, benchmark_read<parse>};
}

const parser parsers[] = {
    make_parser<zmij::read>("zmij"),
#if USE_FAST_FLOAT
    make_parser<read_fast_float>("fast_float"),
#endif
#if USE_FROM_CHARS
    make_parser<read_from_chars>("from_chars"),
#endif
    make_parser<read_strtod>("strtod"),
};

// Checks that every parser reads each number in `input` up to the end of the
// matching exact span, without an error, and gives the same bits as
// zmij::read with the exact span.
void validate(const dataset& d, bool in_buffer) {
  const std::vector<span>& input = in_buffer ? d.in_buffer : d.exact;
  for (size_t i = 0; i < input.size(); ++i) {
    const span& s = input[i];
    const span& exact = d.exact[i];
    double expected = 0;
    zmij::read(exact.first, exact.last, expected);
    for (const parser& p : parsers) {
      double value = 0;
      errno = 0;
      const char* end = p.parse(s.first, s.last, value);
      // C allows ERANGE for subnormals, which are in range.
      bool range_error =
          errno == ERANGE && (value == 0 || !std::isfinite(value));
      const char* error = nullptr;
      if (end != exact.last)
        error = "doesn't stop at the end of";
      else if (range_error)
        error = "reports an error on";
      else if (memcmp(&value, &expected, sizeof(value)) != 0)
        error = "gives different bits on";
      if (error) {
        throw std::runtime_error(
            std::string(p.name) + " (" + d.name +
            (in_buffer ? ", in buffer) " : ", exact span) ") + error + " \"" +
            std::string(exact.first, exact.last) + "\"");
      }
    }
  }
}

// Registers <dataset>/<exact|buffer>/<parser> benchmarks.
void register_benchmarks(const dataset& d) {
  for (bool in_buffer : {false, true}) {
    validate(d, in_buffer);
    for (const parser& p : parsers) {
      std::string name = d.name + (in_buffer ? "/buffer/" : "/exact/") + p.name;
      benchmark::RegisterBenchmark(name.c_str(), p.run, &d, in_buffer);
    }
  }
}

}  // namespace

auto main(int argc, char** argv) -> int try {
  // Arguments other than flags are files to read.
  int out = 1;
  for (int i = 1; i < argc; ++i) {
    if (strncmp(argv[i], "--", 2) == 0)
      argv[out++] = argv[i];
    else
      add_dataset(dataset_name(argv[i]), load(argv[i]));
  }
  argc = out;
  add_generated_datasets();
  for (const dataset& d : datasets) register_benchmarks(d);

  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
