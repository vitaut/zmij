# 🐉 Żmij

[![CI](https://github.com/vitaut/zmij/actions/workflows/ci.yml/badge.svg)](
https://github.com/vitaut/zmij/actions/workflows/ci.yml)

Fast floating-point parsing and formatting for C and C++

## Features

### Formatting

* Shortest correctly rounded decimal representation that round-trips to the
  original value, with output similar to Python's
* Scientific, fixed, and general formatting with a given precision (like
  `printf`'s `%e`/`%f`/`%g`)
* Hexadecimal floating-point formatting (like `printf`'s `%a`)
* `float`, `double`, and `long double` support (IEEE 754 binary32/64/128 and
  x87 80-bit extended)
* Integer formatting, including 128-bit integers where supported
* Optional [`std::to_chars`][to-chars]-style API, several times faster than
  common standard library implementations
* Safer API than classic `dtoa`

### Parsing

* Correctly rounded decimal conversion in any floating-point rounding mode
* Optional decimal point and exponent
* Case-insensitive recognition of `inf`, `infinity`, and `nan`

### General

* Locale-independent conversions
* High [performance](#performance)
* [Formal verification in Lean](#correctness)
* Small binary size
* Fast [compile time](#compile-time)
* Negative zero dependencies
* Small, clean codebase consisting of one
  [source file](https://github.com/vitaut/zmij/blob/main/zmij.cc) and a
  [header](https://github.com/vitaut/zmij/blob/main/zmij.h)
* Permissive [license](https://github.com/vitaut/zmij/blob/main/LICENSE)

## Usage

```c++
#include "zmij.h"

int main() {
  char buf[zmij::double_buffer_size];
  auto result = zmij::write(buf, sizeof(buf), 3.14159);  // "3.14159"

  double value;
  auto next = zmij::read(buf, result.out, value);
  return next == result.out && value == 3.14159 ? 0 : 1;
}
```

`write` doesn't append a null terminator. In its result, `out` points past the
output and `size` is the length of the complete representation, so the output is
truncated if `size` is larger than the buffer. `read` returns a pointer past the
number or the start of the input on failure.

To specify the number of digits after the decimal point, use `write_fixed`.

```c++
result = zmij::write_fixed(buf, sizeof(buf), 3.14159, 2);  // "3.14"
```

In C, use `zmij_write`, which returns only a pointer past the output.

```c
#include "zmij-c.h"

char buf[zmij_double_buffer_size];
char* end = zmij_write(buf, sizeof(buf), 3.14159);
```

For a [`std::to_chars`][to-chars]-style API in C++14 or later, include
`zmij-to-chars.h`.

```c++
auto result = zmij::to_chars(buf, buf + sizeof(buf), 3.14159);
```

## Building

With Żmij in a subdirectory named `zmij`, link your CMake target to
`zmij::zmij` for the C++ API.

```cmake
set(ZMIJ_TEST OFF)
set(ZMIJ_EXAMPLE OFF)
add_subdirectory(zmij)
target_link_libraries(myapp PRIVATE zmij::zmij)
```

For the C API, compile [zmij.c](zmij.c) with your project and include
[zmij-c.h](zmij-c.h).

## Performance

### Formatting

These benchmarks measure the time to format a `double` as a string.

On an Apple M5 Max running macOS, compiled with Clang 21.0, Żmij is more than
7x faster than [Ryū](https://github.com/ulfjack/ryu), used by multiple C++
standard library implementations, ~13x faster than
[double-conversion](https://github.com/google/double-conversion) and ~100x
faster than `sprintf` on
[dtoa-benchmark](https://github.com/fmtlib/dtoa-benchmark).

**Conversion time (smaller is better):**

<a href="https://fmtlib.github.io/dtoa-benchmark/results/apple-m5-max_macos_clang21.0_ab145b9.html">
  <img width="820" height="370" alt="Mean conversion time on Apple M5 Max"
       src="test/charts/apple-m5-max-mean.svg" />
</a>

`ostringstream` and `sprintf` are left out of the charts to keep the faster
methods readable.

<details>
<summary>Conversion time by digit count on Apple M5 Max</summary>

<a href="https://fmtlib.github.io/dtoa-benchmark/results/apple-m5-max_macos_clang21.0_ab145b9.html">
  <img width="820" height="650" alt="Time vs. digit count on Apple M5 Max"
       src="test/charts/apple-m5-max-by-digits.svg" />
</a>

</details>

On an AMD EPYC 7C13 (Milan) running Linux, compiled with GCC 13.3, Żmij is
~3.8x faster than Ryū, ~7x faster than double-conversion and ~34x faster than
`sprintf`.

**Conversion time (smaller is better):**

<a href="https://fmtlib.github.io/dtoa-benchmark/results/epyc-7c13_linux_gcc13.3_ee50fc8.html">
  <img width="820" height="370" alt="Mean conversion time on AMD EPYC 7C13"
       src="test/charts/epyc-7c13-mean.svg" />
</a>

`ostringstream` and `sprintf` are left out of the charts to keep the faster
methods readable.

<details>
<summary>Conversion time by digit count on AMD EPYC 7C13</summary>

<a href="https://fmtlib.github.io/dtoa-benchmark/results/epyc-7c13_linux_gcc13.3_ee50fc8.html">
  <img width="820" height="650" alt="Time vs. digit count on AMD EPYC 7C13"
       src="test/charts/epyc-7c13-by-digits.svg" />
</a>

</details>

<!-- ### Parsing

     Add parsing results against fast_float, std::from_chars and strtod
     with the input data, hardware, compiler and benchmark link. -->

## Correctness

The nearest `double` to 0.1 is slightly larger than 0.1.
Żmij writes it as `0.1` because those three characters are enough to recover
the original value. When several shortest decimals round-trip, Żmij chooses
the closest one, breaking ties by rounding to even.

The [Lean proof](test/Core.lean) establishes when the decimal selection rule
produces a shortest, correctly rounded result. [Zmij.lean](test/Zmij.lean)
shows how the regular binary64 formatting path implements that rule.

## Compile time

Compile time is ~135ms by default and ~180ms with optimizations enabled as
measured by

```
% time c++ -c zmij.cc [-O2]
```

taking the best of 3 runs.

## Languages

* C++: https://github.com/vitaut/zmij/blob/main/zmij.cc
  (reference implementation)
* C: https://github.com/vitaut/zmij/blob/main/zmij.c
* C#: https://github.com/nuskey8/Zmij.NET
* Java: [Zmij.java][smithy-java-zmij] (part of Smithy Java)
* Odin: https://github.com/odin-lang/Odin/blob/master/core/strconv/zmij.odin
  (in the standard library)
* R: https://github.com/nanxstats/zmij (bindings to the Rust port)
* Rust: https://github.com/dtolnay/zmij (used by serde_json)
* Zig: https://github.com/de-sh/zmij

## Users

* [Apache Fory](https://github.com/apache/fory): a multi-language serialization
  framework
* [Beef](https://github.com/beefytech/Beef): a performance-oriented compiled
  programming language
* [Bun](https://github.com/oven-sh/bun): a popular JavaScript runtime, via
  JavaScriptCore
* [ClickHouse](https://github.com/ClickHouse/ClickHouse): a real-time analytics
  database management system
* [Firefox](https://github.com/mozilla-firefox/firefox): a major web browser and
  JavaScript engine
* [{fmt}](https://github.com/fmtlib/fmt): a modern formatting library
* [Glaze](https://github.com/stephenberry/glaze): a fast serialization and
  reflection library for C++
* [Ladybird](https://github.com/LadybirdBrowser/ladybird): a truly independent
  web browser
* [MoarVM](https://github.com/MoarVM/MoarVM): a virtual machine built for
  Rakudo, the Raku compiler
* [nlohmann/json](https://github.com/nlohmann/json): JSON for Modern C++
* [simdjson](https://github.com/simdjson/simdjson): a leading high-performance
  C++ JSON library
* [Smithy Java](https://github.com/smithy-lang/smithy-java): a Smithy code
  generator for Java
* [WebKit](https://github.com/WebKit/WebKit): the browser engine used by Safari
  and other applications

## Name

Żmij (pronounced roughly zhmeey or more precisely /ʐmij/) is a Polish word that
refers to a mythical dragon- or serpent-like creature, continuing the dragon
theme [started by Steele and White](https://fmt.dev/papers/p372-steele.pdf).

A nice bonus is that the name even contains a "floating point" in its first
letter. And to quote Aras Pranckevičius, "Żmij is also literally a beast."

## Acknowledgements

We would like to express our gratitude to the individuals who have made
**Żmij** possible:

* Victor Zverovich ([@vitaut](https://github.com/vitaut)) - Original author and
  maintainer of Żmij.

* Tobias Schlüter ([@TobiSchluter](https://github.com/TobiSchluter)) -
  Contributed significant performance and portability improvements, including
  SIMD/SSE support and core algorithm refinements that enhance execution speed
  and cross-platform compatibility.

* Dougall Johnson ([@dougallj](https://github.com/dougallj)) – Authored the
  NEON implementation and contributed many optimization ideas, substantially
  improving performance on ARM platforms.

* Alex Guteniev ([@AlexGuteniev](https://github.com/AlexGuteniev)) -
  Contributed multiple fixes and improvements across build systems, platform
  compatibility, and testing infrastructure.

* Xiang JunBo ([@xjb714](https://github.com/xjb714)) - Contributed
  high-performance BCD digit extraction algorithm and additional optimization
  ideas used across scalar and SIMD code paths. The double path uses xjb's
  $10^{-k-1}$ scaling to eliminate a division from the critical path.

* David Tolnay ([@dtolnay](https://github.com/dtolnay)) - Created and maintains
  the [Rust port of Żmij](https://github.com/dtolnay/zmij), expanding the
  algorithm's reach and adoption in the Rust ecosystem.

* Raffaello Giulietti - Author of the Schubfach algorithm, whose work forms a
  foundational basis for Żmij.

* Yaoyuan Guo ([@ibireme](https://github.com/ibireme)) - Author of the yy
  algorithm, whose ideas influenced key optimizations used in Żmij.

* Junekey Jeon ([@jk-jeon](https://github.com/jk-jeon)) - Author of the
  Dragonbox algorithm, which informed design and benchmarking comparisons for
  Żmij, as well as the `to_decimal` API.

* Community contributors who provided feedback, issues, suggestions, and
  occasional commits, helping improve the robustness and performance of Żmij.

[to-chars]: https://en.cppreference.com/w/cpp/utility/to_chars
[smithy-java-zmij]: https://github.com/smithy-lang/smithy-java/blob/main/codecs/codec-commons/src/main/java/software/amazon/smithy/java/codecs/commons/Zmij.java
