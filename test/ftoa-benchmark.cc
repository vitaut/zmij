// Benchmark for https://github.com/vitaut/zmij/.
//
// Copyright (c) 2025 - present, Victor Zverovich
// Distributed under the MIT license (see LICENSE).

#include "benchmark.h"
#include "dragonbox/dragonbox_to_chars.h"
#include "zmij.h"

auto ftoa_zmij(float value, char* buffer) -> char* {
  return get_end(buffer, zmij::write(buffer, zmij::float_buffer_size, value));
}

REGISTER_FTOA(zmij);

auto ftoa_dragonbox(float value, char* buffer) -> char* {
  return jkj::dragonbox::to_chars(value, buffer,
                                  jkj::dragonbox::policy::cache::full);
}

REGISTER_FTOA(dragonbox);
