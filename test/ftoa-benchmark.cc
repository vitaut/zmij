// Benchmark for https://github.com/vitaut/zmij/.
//
// Copyright (c) 2025 - present, Victor Zverovich
// Distributed under the MIT license (see LICENSE).

#include "benchmark.h"
#include "dragonbox/dragonbox_to_chars.h"
#include "zmij-to-chars.h"
#include "zmij.h"

auto ftoa_zmij(float value, char* buffer) -> char* {
  using result = decltype(zmij::write(buffer, zmij::float_buffer_size, value));
  // `reinterpret_cast`s here keep both branches well-formed regardless of
  // whether `zmij::write` returns `char*` or an integer count, which has
  // varied across the project's history. The cast is a no-op in the live
  // branch and never runs in the discarded one.
  if constexpr (std::is_same_v<result, char*>)
    return reinterpret_cast<char*>(
        zmij::write(buffer, zmij::float_buffer_size, value));
  else if constexpr (!std::is_same_v<result, int>)
    return buffer + reinterpret_cast<size_t>(
                        zmij::write(buffer, zmij::float_buffer_size, value));
  return nullptr;
}

REGISTER_FTOA(zmij);

template <zmij::format fmt>
static auto shortest_to_chars(float value, char* buf) -> char* {
  char* end = buf + zmij::buffer_sizes<float>::scientific;
  return zmij::to_chars(buf, end, value, fmt).ptr;
}

static int register_ftoa_general = register_method_<float>(
    "zmij/general", shortest_to_chars<zmij::format::general>);
static int register_ftoa_scientific = register_method_<float>(
    "zmij/scientific", shortest_to_chars<zmij::format::scientific>);

auto ftoa_dragonbox(float value, char* buffer) -> char* {
  return jkj::dragonbox::to_chars(value, buffer,
                                  jkj::dragonbox::policy::cache::full);
}

REGISTER_FTOA(dragonbox);
