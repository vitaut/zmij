// Tests for https://github.com/vitaut/zmij/.
//
// Copyright (c) 2025 - present, Victor Zverovich
// Distributed under the MIT license (see LICENSE).

#ifndef ZMIJ_C
#  include "zmij.h"

#  include "zmij-to-chars.h"
#  define ZMIJ_C 0
#else
extern "C" {
#  include "zmij-c.h"
}

// Map the C API onto the C++ spellings so the shared tests below can run
// against either implementation.
namespace zmij {
enum {
  float_buffer_size = zmij_float_buffer_size,
  double_buffer_size = zmij_double_buffer_size,
};

template <typename Float> struct buffer_sizes;
template <> struct buffer_sizes<float> {
  static const size_t scientific = zmij_float_scientific_buffer_size;
  static const size_t fixed = zmij_float_fixed_buffer_size;
  static const size_t hex = zmij_float_hex_buffer_size;
};
template <> struct buffer_sizes<double> {
  static const size_t scientific = zmij_double_scientific_buffer_size;
  static const size_t fixed = zmij_double_fixed_buffer_size;
  static const size_t hex = zmij_double_hex_buffer_size;
};

enum { nonfinite_exp = zmij_nonfinite_exp };

auto to_decimal(double value) noexcept -> zmij_decimal {
  return zmij_to_decimal(value);
}
auto to_decimal(float value) noexcept -> zmij_decimal {
  return zmij_to_decimal_f(value);
}

struct write_result {
  char* out;
  size_t size;  // Always 0 because the C API doesn't report the full length.
};

auto write(char* out, size_t n, double value) noexcept -> write_result {
  return {zmij_write(out, n, value)};
}
auto write(char* out, size_t n, float value) noexcept -> write_result {
  return {zmij_write_f(out, n, value)};
}
auto write_scientific(char* out, size_t n, double value, int precision) noexcept
    -> write_result {
  return {zmij_write_scientific(out, n, value, precision)};
}
auto write_scientific(char* out, size_t n, float value, int precision) noexcept
    -> write_result {
  return {zmij_write_scientific_f(out, n, value, precision)};
}
auto write_general(char* out, size_t n, double value, int precision) noexcept
    -> write_result {
  return {zmij_write_general(out, n, value, precision)};
}
auto write_general(char* out, size_t n, float value, int precision) noexcept
    -> write_result {
  return {zmij_write_general_f(out, n, value, precision)};
}
auto write_fixed(char* out, size_t n, double value, int precision) noexcept
    -> write_result {
  return {zmij_write_fixed(out, n, value, precision)};
}
auto write_fixed(char* out, size_t n, float value, int precision) noexcept
    -> write_result {
  return {zmij_write_fixed_f(out, n, value, precision)};
}
auto write_hex(char* out, size_t n, double value) noexcept -> write_result {
  return {zmij_write_hex(out, n, value)};
}
auto write_hex(char* out, size_t n, float value) noexcept -> write_result {
  return {zmij_write_hex_f(out, n, value)};
}
}  // namespace zmij
#endif

#include <gtest/gtest.h>
#include <stdint.h>  // uint64_t
#include <stdio.h>   // snprintf
#include <stdlib.h>  // atoi, strtod, strtof, strtold
#include <string.h>  // memcpy

#include <cfenv>   // fesetround
#include <cmath>   // std::ldexp, std::isinf
#include <limits>  // std::numeric_limits
#include <random>  // std::mt19937_64
#include <string>  // std::string
#include <vector>  // std::vector

#include "dragonbox/dragonbox_to_chars.h"
#include "fmt/format.h"

typedef long double long_double;

auto to_shortest(double value) -> std::string {
  char buffer[zmij::double_buffer_size + 1] = {};
  memset(buffer, '?', sizeof(buffer));
  auto end = zmij::write(buffer + 1, sizeof(buffer), value).out;
  if (buffer[0] != '?') throw std::runtime_error("buffer underrun");
  return {buffer + 1, end};
}

auto to_shortest(float value) -> std::string {
  char buffer[zmij::float_buffer_size] = {};
  auto end = zmij::write(buffer, sizeof(buffer), value).out;
  return {buffer, end};
}

// Formats dragonbox's shortest decimal for a positive finite value the way
// zmij::write does, as an independent oracle.
template <typename Float> auto dragonbox_shortest(Float value) -> std::string {
  int max_fixed_dec_exp = sizeof(Float) == sizeof(double) ? 15 : 6;
  auto ref = jkj::dragonbox::to_decimal(value);
  std::string digits = std::to_string(ref.significand);
  int num_digits = int(digits.size());
  int dec_exp = ref.exponent + num_digits - 1;  // exponent of the leading digit
  if (dec_exp < -4 || dec_exp > max_fixed_dec_exp) {  // scientific
    std::string sig_str = num_digits == 1
                              ? digits
                              : digits.substr(0, 1) + "." + digits.substr(1);
    return sig_str + fmt::format("e{:+03d}", dec_exp);
  }
  int point = dec_exp + 1;  // digits left of the decimal point
  if (point <= 0) return "0." + std::string(-point, '0') + digits;
  if (point >= num_digits) return digits + std::string(point - num_digits, '0');
  return digits.substr(0, point) + "." + digits.substr(point);
}

TEST(float_test, normal) {
  EXPECT_EQ(to_shortest(6.62607e-34f), "6.62607e-34");
  EXPECT_EQ(to_shortest(1.342178e+08f), "1.342178e+08");
  EXPECT_EQ(to_shortest(1.3421781e+08f), "1.3421781e+08");
}

TEST(float_test, extra_digit_boundary) {
  EXPECT_EQ(to_shortest(2.0679402e+29f), "2.0679402e+29");
  // The nearest cases on either side of the boundary.
  EXPECT_EQ(to_shortest(3.4986711e-32f), "3.4986711e-32");
  EXPECT_EQ(to_shortest(3.6364662e+25f), "3.6364662e+25");
}

TEST(float_test, subnormal) {
  EXPECT_EQ(to_shortest(std::numeric_limits<float>::denorm_min()), "1e-45");
}

// Every power of two, subnormal ones included, and its neighbors one ulp below
// and above. Normal powers of two take to_decimal's irregular branch, which
// relies on this covering all of them.
template <typename Float> void check_powers_of_two() {
  using limits = std::numeric_limits<Float>;
  int min_exp = limits::min_exponent - limits::digits;  // denorm_min
  for (int exp = min_exp; exp < limits::max_exponent; ++exp) {
    Float pow2 = std::ldexp(Float(1), exp);
    for (Float value : {std::nextafter(pow2, Float(0)), pow2,
                        std::nextafter(pow2, limits::infinity())}) {
      if (value == 0) continue;  // below denorm_min
      EXPECT_EQ(to_shortest(value), dragonbox_shortest(value))
          << "near 2**" << exp;
      // Dragonbox removes trailing zeros from the significand.
      auto dec = zmij::to_decimal(value);
      ASSERT_NE(dec.sig, 0) << "near 2**" << exp;
      while (dec.sig % 10 == 0) {
        dec.sig /= 10;
        ++dec.exp;
      }
      auto ref = jkj::dragonbox::to_decimal(value);
      EXPECT_EQ(dec.sig, ref.significand) << "near 2**" << exp;
      EXPECT_EQ(dec.exp, ref.exponent) << "near 2**" << exp;
      EXPECT_FALSE(dec.negative);
    }
  }
}

TEST(float_test, powers_of_two) { check_powers_of_two<float>(); }

TEST(float_test, no_overrun) {
  char buffer[zmij::float_buffer_size + 1];
  memset(buffer, '?', sizeof(buffer));
  auto end = zmij::write(buffer, zmij::float_buffer_size, -1.00000005e+15f).out;
  EXPECT_EQ(std::string(buffer, end), std::string("-1.00000005e+15"));
  EXPECT_EQ(buffer[zmij::float_buffer_size], '?');
}

TEST(float_test, no_buffer) {
  float value = 6.62607e-34;
  char buffer[zmij::float_buffer_size];
  auto end = zmij::write(buffer, sizeof(buffer), value).out;
  std::string result(buffer, end);
  EXPECT_EQ(result, "6.62607e-34");
}

TEST(float_test, fixed_with_zeros) {
  EXPECT_EQ(to_shortest(43210.0f), "43210");
  EXPECT_EQ(to_shortest(43210.1f), "43210.1");
  EXPECT_EQ(to_shortest(10000.f), "10000");
}

// Writes `value` with `precision` digits after the point in scientific format.
static auto to_scientific(float value, int precision) -> std::string {
  char buffer[zmij::buffer_sizes<float>::scientific];
  return {buffer,
          zmij::write_scientific(buffer, sizeof(buffer), value, precision).out};
}
static auto to_scientific(double value, int precision) -> std::string {
  char buffer[zmij::buffer_sizes<double>::scientific];
  return {buffer,
          zmij::write_scientific(buffer, sizeof(buffer), value, precision).out};
}

// Writes `value` with up to `precision` significant digits in general format.
static auto to_general(float value, int precision) -> std::string {
  char buffer[zmij::buffer_sizes<float>::scientific];
  return {buffer,
          zmij::write_general(buffer, sizeof(buffer), value, precision).out};
}
static auto to_general(double value, int precision) -> std::string {
  char buffer[zmij::buffer_sizes<double>::scientific];
  return {buffer,
          zmij::write_general(buffer, sizeof(buffer), value, precision).out};
}

// Writes `value` with exactly `precision` digits after the point.
static auto to_fixed(float value, int precision) -> std::string {
  char buffer[zmij::buffer_sizes<float>::fixed];
  return {buffer,
          zmij::write_fixed(buffer, sizeof(buffer), value, precision).out};
}
static auto to_fixed(double value, int precision) -> std::string {
  char buffer[zmij::buffer_sizes<double>::fixed];
  return {buffer,
          zmij::write_fixed(buffer, sizeof(buffer), value, precision).out};
}

template <typename Float> static auto to_hex(Float value) -> std::string {
  char buffer[zmij::buffer_sizes<Float>::hex];
  return {buffer, zmij::write_hex(buffer, sizeof(buffer), value).out};
}

#if !ZMIJ_C
TEST(float_test, to_chars) {
  char buffer[zmij::float_buffer_size];
  auto result = zmij::to_chars(buffer, buffer + sizeof(buffer), 6.62607e-34f);
  EXPECT_EQ(result.ec, std::errc());
  EXPECT_EQ(std::string(buffer, result.ptr), "6.62607e-34");

  // Too small: truncated output, ptr == last, value_too_large.
  char small[3] = {'?', '?', '?'};
  result = zmij::to_chars(small, small + 2, 1.25f);
  EXPECT_EQ(result.ec, std::errc::value_too_large);
  EXPECT_EQ(result.ptr, small + 2);
  EXPECT_EQ(std::string(small, sizeof(small)), "1.?");
}

TEST(float_test, to_chars_format) {
  char buffer[zmij::buffer_sizes<float>::fixed];
  auto result = zmij::to_chars(buffer, buffer + sizeof(buffer), 1.5f,
                               zmij::chars_format::scientific, 2);
  EXPECT_EQ(result.ec, std::errc());
  EXPECT_EQ(std::string(buffer, result.ptr), "1.50e+00");

  // Matching printf, `general` treats precision 0 as 1 significant digit.
  result = zmij::to_chars(buffer, buffer + sizeof(buffer), 1.5f,
                          zmij::chars_format::general, 0);
  EXPECT_EQ(result.ec, std::errc());
  EXPECT_EQ(std::string(buffer, result.ptr), "2");

  // Large precision routes through the exact writer and matches printf (which
  // promotes the float to the same double value).
  char big[64], ref[64];
  result = zmij::to_chars(big, big + sizeof(big), 0.1f,
                          zmij::chars_format::scientific, 20);
  EXPECT_EQ(result.ec, std::errc());
  snprintf(ref, sizeof(ref), "%.20e", 0.1f);
  EXPECT_EQ(std::string(big, result.ptr), std::string(ref));

  // `hex` writes `precision` fractional hex digits (no 0x prefix); a negative
  // precision selects the shortest form.
  result = zmij::to_chars(buffer, buffer + sizeof(buffer), 1.5f,
                          zmij::chars_format::hex, 10);
  EXPECT_EQ(result.ec, std::errc());
  EXPECT_EQ(std::string(buffer, result.ptr), "1.8000000000p+0");
  result = zmij::to_chars(buffer, buffer + sizeof(buffer), 1.5f,
                          zmij::chars_format::hex, -1);
  EXPECT_EQ(result.ec, std::errc());
  EXPECT_EQ(std::string(buffer, result.ptr), "1.8p+0");

  // Format without precision writes the shortest round-tripping form, same as
  // the double path (see double_test.to_chars_format for the %g rule).
  auto shortest = [&](zmij::chars_format f, float value) {
    auto r = zmij::to_chars(buffer, buffer + sizeof(buffer), value, f);
    EXPECT_EQ(r.ec, std::errc());
    return std::string(buffer, r.ptr);
  };
  EXPECT_EQ(shortest(zmij::chars_format::hex, 1.5f), "1.8p+0");
  // Like std::to_chars, float subnormals keep the float's minimum exponent
  // rather than being widened to double.
  auto float_denorm_min = std::numeric_limits<float>::denorm_min();
  EXPECT_EQ(shortest(zmij::chars_format::hex, float_denorm_min),
            "0.000002p-126");
  result = zmij::to_chars(buffer, buffer + sizeof(buffer), 0x0.8p-126f,
                          zmij::chars_format::hex, 1);
  EXPECT_EQ(result.ec, std::errc());
  EXPECT_EQ(std::string(buffer, result.ptr), "0.8p-126");
  result = zmij::to_chars(buffer, buffer + sizeof(buffer), 0x1.f8p+0f,
                          zmij::chars_format::hex, 1);
  EXPECT_EQ(result.ec, std::errc());
  EXPECT_EQ(std::string(buffer, result.ptr), "2.0p+0");
  EXPECT_EQ(shortest(zmij::chars_format::scientific, 1.5f), "1.5e+00");
  EXPECT_EQ(shortest(zmij::chars_format::fixed, 0.0001f), "0.0001");
  // Fixed output of a power of two must round-trip like the other formats.
  EXPECT_EQ(shortest(zmij::chars_format::fixed, 0x1p-96f),
            "0.000000000000000000000000000012621775");
  for (int e = -149; e <= 127; ++e) {
    float value = std::ldexp(1.0f, e);
    EXPECT_EQ(
        strtof(shortest(zmij::chars_format::fixed, value).c_str(), nullptr),
        value)
        << "e=" << e;
  }
  EXPECT_EQ(shortest(zmij::chars_format::general, 100.0f), "1e+02");
  EXPECT_EQ(shortest(zmij::chars_format::general, 1234567.0f), "1234567");
  EXPECT_EQ(shortest(zmij::chars_format::scientific, -65.61362f),
            "-6.561362e+01");
  EXPECT_EQ(shortest(zmij::chars_format::general,
                     std::numeric_limits<float>::denorm_min() * 123),
            "1.72e-43");
}
#endif  // !ZMIJ_C

TEST(float_test, to_decimal) {
  auto dec = zmij::to_decimal(6.62607e-34f);
  EXPECT_EQ(dec.sig, 66260700);
  EXPECT_EQ(dec.exp, -41);
  EXPECT_EQ(dec.negative, false);

  dec = zmij::to_decimal(-1.5f);
  EXPECT_EQ(dec.sig, 15000000);
  EXPECT_EQ(dec.exp, -7);
  EXPECT_EQ(dec.negative, true);

  dec = zmij::to_decimal(-0.0f);
  EXPECT_EQ(dec.sig, 0);
  EXPECT_EQ(dec.exp, 0);
  EXPECT_EQ(dec.negative, true);

  uint32_t garlic = 0;
  memcpy(&garlic, "🧄", 4);
  uint32_t bits = 0x7F800000 | (garlic & 0x7FFFFF);
  float garlic_nan = 0;
  memcpy(&garlic_nan, &bits, sizeof(bits));
  dec = zmij::to_decimal(garlic_nan);
  EXPECT_EQ(dec.exp, zmij::nonfinite_exp);
  EXPECT_EQ(dec.sig, garlic & 0x7FFFFF);
}

TEST(float_test, write_precision) {
  EXPECT_EQ(to_scientific(1.5f, 1), "1.5e+00");
  EXPECT_EQ(to_scientific(9.99f, 1), "1.0e+01");   // carry
  EXPECT_EQ(to_scientific(2.5f, 0), "2e+00");      // round half to even
  EXPECT_EQ(to_scientific(-1.5f, 1), "-1.5e+00");  // sign preserved
  EXPECT_EQ(to_scientific(std::numeric_limits<float>::denorm_min(), 0),
            "1e-45");  // subnormal path
  EXPECT_EQ(to_scientific(std::numeric_limits<float>::max(), 8),
            "3.40282347e+38");
}

TEST(float_test, write_fixed) {
  EXPECT_EQ(to_fixed(1.5f, 2), "1.50");
  EXPECT_EQ(to_fixed(2.5f, 0), "2");       // round half to even
  EXPECT_EQ(to_fixed(3.5f, 0), "4");       // round half to even
  EXPECT_EQ(to_fixed(-0.0f, 2), "-0.00");  // sign preserved
  EXPECT_EQ(to_fixed(std::numeric_limits<float>::denorm_min(), 18),
            "0.000000000000000000");
}

// Big precision (> 18) routes write_scientific, write_general, and write_fixed
// through write_big; all must match printf's %e, %g, and %f.
TEST(float_test, write_big) {
  auto check = [](float value, int precision) {
    char buf[200], ref[200];
    char* end = zmij::write_scientific(buf, sizeof(buf), value, precision).out;
    snprintf(ref, sizeof(ref), "%.*e", precision, double(value));
    EXPECT_EQ(std::string(buf, end), std::string(ref))
        << "scientific value=" << value << " precision=" << precision;
    end = zmij::write_general(buf, sizeof(buf), value, precision).out;
    snprintf(ref, sizeof(ref), "%.*g", precision, double(value));
    EXPECT_EQ(std::string(buf, end), std::string(ref))
        << "general value=" << value << " precision=" << precision;
    end = zmij::write_fixed(buf, sizeof(buf), value, precision).out;
    snprintf(ref, sizeof(ref), "%.*f", precision, double(value));
    EXPECT_EQ(std::string(buf, end), std::string(ref))
        << "fixed value=" << value << " precision=" << precision;
  };
  const float values[] = {1.0f, 0.1f, 1.5f, 3.14159f, 3.4028235e38f, 1.4e-45f};
  for (float value : values) {
    for (int precision : {19, 20, 30, 50, 100}) check(value, precision);
  }
}

TEST(double_test, normal) {
  EXPECT_EQ(to_shortest(6.62607015e-34), "6.62607015e-34");

  // Exact half-ulp tie when rounding to nearest integer.
  EXPECT_EQ(to_shortest(5.444310685350916e+14), "544431068535091.6");
}

TEST(double_test, subnormal) {
  EXPECT_EQ(to_shortest(std::numeric_limits<double>::denorm_min()), "5e-324");
  EXPECT_EQ(to_shortest(1e-323), "1e-323");
  EXPECT_EQ(to_shortest(1.2e-322), "1.2e-322");
  EXPECT_EQ(to_shortest(1.5e-323), "1.5e-323");
  EXPECT_EQ(to_shortest(1.24e-322), "1.24e-322");
  EXPECT_EQ(to_shortest(1.234e-320), "1.234e-320");
  EXPECT_EQ(to_shortest(2.2250738585072004e-308), "2.2250738585072004e-308");
}

TEST(double_test, small_int) { EXPECT_EQ(to_shortest(1.0), "1"); }

TEST(double_test, zero) {
  EXPECT_EQ(to_shortest(0.0), "0");
  EXPECT_EQ(to_shortest(-0.0), "-0");
}

TEST(double_test, inf) {
  EXPECT_EQ(to_shortest(std::numeric_limits<double>::infinity()), "inf");
}

TEST(double_test, nan) {
  EXPECT_EQ(to_shortest(-std::numeric_limits<double>::quiet_NaN()), "-nan");
}

TEST(double_test, shorter) {
  // A possibly shorter underestimate is picked (u' in Schubfach).
  EXPECT_EQ(to_shortest(-4.932096661796888e-226), "-4.932096661796888e-226");

  // A possibly shorter overestimate is picked (w' in Schubfach).
  EXPECT_EQ(to_shortest(3.439070283483335e+35), "3.439070283483335e+35");
}

TEST(double_test, single_candidate) {
  // Only an underestimate is in the rounding region (u in Schubfach).
  EXPECT_EQ(to_shortest(6.606854224493745e-17), "6.606854224493745e-17");

  // Only an overestimate is in the rounding region (w in Schubfach).
  EXPECT_EQ(to_shortest(6.079537928711555e+61), "6.079537928711555e+61");
}

#if !ZMIJ_C && defined(__SIZEOF_INT128__)
using u128 = unsigned __int128;

struct mod_hit {
  uint64_t x;
  uint64_t wraps;  // a * x == m * wraps + residue
  u128 residue;
};

// Finds the smallest x <= n with lo <= a * x mod m <= hi, where m == 0 stands
// for 2**128, 0 <= lo <= hi < m and a < m.
static auto first_hit(u128 a, u128 m, u128 lo, u128 hi, uint64_t n, mod_hit& h)
    -> bool {
  if (lo == 0) {
    h = {0, 0, 0};
    return true;
  }
  if (a == 0) return false;
  u128 x = lo / a + (lo % a != 0);
  if (x <= hi / a) {  // a multiple of a lands in [lo, hi] before any wrap
    if (x > n) return false;
    h = {uint64_t(x), 0, a * x};
    return true;
  }
  u128 q = m != 0 ? m / a : (0 - a) / a + 1;
  u128 r = m != 0 ? m % a : (0 - a) % a;
  // The smallest wrap count y has r * y % a in [-hi % a, -lo % a]. Its own
  // wrap count and residue give x without forming m * y.
  mod_hit y;
  if (!first_hit(r, a, (a - hi % a) % a, (a - lo % a) % a, n, y)) return false;
  if (y.x > n / q || lo / a > n) return false;
  u128 rem = lo % a;
  bool carry = y.residue > a - rem;
  u128 x_full = q * y.x + y.wraps + lo / a + 1 + carry;
  if (x_full > n) return false;
  h = {uint64_t(x_full), y.x,
       lo + (carry ? a - (y.residue - (a - rem)) : a - rem - y.residue)};
  return true;
}

// Returns the doubles whose fractional part in the regular path lands within
// five units of a rounding threshold: half_ulp, 2**64 - half_ulp or one of the
// nine digit boundaries.
static auto boundary_cases() -> std::vector<uint64_t> {
  using namespace zmij::detail;
  std::vector<uint64_t> cases;
  for (int raw_exp = 1; raw_exp < 2047; ++raw_exp) {
    int bin_exp = raw_exp - 1075;
    int dec_exp = compute_dec_exp(bin_exp);
    int exp_shift = compute_exp_shift(bin_exp, dec_exp + 1);
    uint128 pow10 = compute_pow10(-dec_exp - 1);
    // exp_shift is in [-3, 0]. Dropping that many bits of pow10 leaves the
    // top 64 bits of a * bin_sig mod 2**128 at most one below the fraction.
    u128 a = (u128(pow10.hi) << 64 | pow10.lo) >> -exp_shift;
    uint64_t half_ulp = pow10.hi >> (1 - exp_shift);
    uint64_t thresholds[11] = {half_ulp, 0 - half_ulp};
    for (int d = 1; d <= 9; ++d) {
      thresholds[d + 1] =
          uint64_t(((u128(d) << 64) - (u128(1) << 63) - 6) / 10);
    }
    uint64_t max_sig = (uint64_t(1) << 53) - 1;
    for (uint64_t t : thresholds) {
      u128 lo = u128(t - 5) << 64, hi = u128(t + 5) << 64 | ~uint64_t(0);
      std::vector<uint64_t> hits;
      uint64_t sig = raw_exp == 1 ? 1 : uint64_t(1) << 52;
      for (; sig <= max_sig && hits.size() <= 512; ++sig) {
        u128 c = a * sig;
        mod_hit h = {0, 0, 0};
        if ((c < lo || c > hi) &&
            !first_hit(a, 0, lo - c, hi - c, max_sig - sig, h)) {
          break;
        }
        sig += h.x;
        hits.push_back((uint64_t(raw_exp - 1) << 52) + sig);
      }
      // Past 512 hits, a window is a cluster of exact ties that share one
      // fraction, and the first two stand for the rest.
      if (hits.size() > 512) hits.resize(2);
      cases.insert(cases.end(), hits.begin(), hits.end());
    }
  }
  return cases;
}

TEST(double_test, boundaries) {
  std::vector<uint64_t> cases = boundary_cases();
  EXPECT_GT(cases.size(), 5000u);
  for (uint64_t bits : cases) {
    double value = 0;
    memcpy(&value, &bits, sizeof(value));
    EXPECT_EQ(to_shortest(value), dragonbox_shortest(value)) << "bits=" << bits;
  }
}
#endif  // !ZMIJ_C && defined(__SIZEOF_INT128__)

TEST(double_test, powers_of_two) { check_powers_of_two<double>(); }

TEST(double_test, fixed_with_zeros) {
  EXPECT_EQ(to_shortest(43210.0), "43210");
  EXPECT_EQ(to_shortest(43210.1), "43210.1");
  EXPECT_EQ(to_shortest(10000.0), "10000");
  EXPECT_EQ(to_shortest(-5942736479622170.0), "-5942736479622170");
}

TEST(double_test, no_overrun) {
  char buffer[zmij::double_buffer_size + 1];
  memset(buffer, '?', sizeof(buffer));
  auto end =
      zmij::write(buffer, zmij::double_buffer_size, -1.2345678901234567e+123)
          .out;
  EXPECT_EQ(std::string(buffer, end), std::string("-1.2345678901234567e+123"));
  EXPECT_EQ(buffer[zmij::double_buffer_size], '?');
}

TEST(double_test, no_underrun) { to_shortest(9.061488e+15); }

TEST(double_test, no_buffer) {
  double value = 6.62607015e-34;
  char buffer[zmij::double_buffer_size];
  auto end = zmij::write(buffer, sizeof(buffer), value).out;
  std::string result(buffer, end);
  EXPECT_EQ(result, "6.62607015e-34");
}

TEST(double_test, write_truncated) {
  const std::string expected = "-1.25";
  for (size_t n : {size_t(0), size_t(4), size_t(5),
                   size_t(zmij::double_buffer_size)}) {
    SCOPED_TRACE(n);
    char buf[zmij::double_buffer_size + 1];
    memset(buf, '?', sizeof(buf));
    auto result = zmij::write(buf, n, -1.25);
    EXPECT_EQ(std::string(buf, result.out), expected.substr(0, n));
    EXPECT_EQ(buf[n], '?');
    if (!ZMIJ_C) EXPECT_EQ(result.size, expected.size());
  }
}

#if !ZMIJ_C
TEST(double_test, to_chars) {
  char buffer[zmij::double_buffer_size];
  auto result = zmij::to_chars(buffer, buffer + sizeof(buffer), 6.62607015e-34);
  EXPECT_EQ(result.ec, std::errc());
  EXPECT_EQ(std::string(buffer, result.ptr), "6.62607015e-34");

  // Exact fit succeeds ("1.25" is 4 characters).
  result = zmij::to_chars(buffer, buffer + 4, 1.25);
  EXPECT_EQ(result.ec, std::errc());
  EXPECT_EQ(std::string(buffer, result.ptr), "1.25");

  // Too small: truncated output, ptr == last, value_too_large.
  char small[3] = {'?', '?', '?'};
  result = zmij::to_chars(small, small + 2, 1.25);
  EXPECT_EQ(result.ec, std::errc::value_too_large);
  EXPECT_EQ(result.ptr, small + 2);
  EXPECT_EQ(std::string(small, sizeof(small)), "1.?");
}

TEST(double_test, to_chars_format) {
  char buffer[zmij::buffer_sizes<double>::fixed];
  auto fmt = [&](zmij::chars_format f, int precision, double value) {
    auto r =
        zmij::to_chars(buffer, buffer + sizeof(buffer), value, f, precision);
    EXPECT_EQ(r.ec, std::errc());
    return std::string(buffer, r.ptr);
  };
  EXPECT_EQ(fmt(zmij::chars_format::fixed, 2, 1.5), "1.50");
  EXPECT_EQ(fmt(zmij::chars_format::fixed, 0, 2.5), "2");  // ties to even
  EXPECT_EQ(fmt(zmij::chars_format::fixed, 0, 0.5), "0");
  EXPECT_EQ(fmt(zmij::chars_format::fixed, 0, std::nextafter(0.5, 1.0)), "1");
  EXPECT_EQ(fmt(zmij::chars_format::fixed, 1, 1.25), "1.2");
  EXPECT_EQ(fmt(zmij::chars_format::fixed, 1, std::nextafter(1.25, 2.0)), "1.3");
  EXPECT_EQ(fmt(zmij::chars_format::scientific, 4, 1234.5678), "1.2346e+03");
  EXPECT_EQ(fmt(zmij::chars_format::scientific, 0, 2.5), "2e+00");
  EXPECT_EQ(fmt(zmij::chars_format::general, 6, 1234.5678), "1234.57");

  // Matching printf: `general` treats precision 0 as 1, and a negative
  // precision defaults to 6.
  EXPECT_EQ(fmt(zmij::chars_format::general, 0, 1234.5678), "1e+03");
  EXPECT_EQ(fmt(zmij::chars_format::fixed, -1, 1.5), "1.500000");
  EXPECT_EQ(fmt(zmij::chars_format::scientific, -1, 1.5), "1.500000e+00");

  // `hex` writes `precision` fractional hex digits (no 0x prefix); a negative
  // precision selects the shortest form. Specials keep their "inf"/"nan"
  // spelling (no prefix to strip).
  EXPECT_EQ(fmt(zmij::chars_format::hex, 10, 1.5), "1.8000000000p+0");
  EXPECT_EQ(fmt(zmij::chars_format::hex, 0, -2.0), "-1p+1");
  EXPECT_EQ(fmt(zmij::chars_format::hex, 6, 0.0), "0.000000p+0");
  EXPECT_EQ(fmt(zmij::chars_format::hex, -1, 1.5), "1.8p+0");  // shortest
  // Rounding carries into the leading digit instead of the exponent, and ties
  // round to an even last digit, which may be the leading one.
  EXPECT_EQ(fmt(zmij::chars_format::hex, 1, 0x1.f8p+0), "2.0p+0");
  EXPECT_EQ(fmt(zmij::chars_format::hex, 1, 0x1.e8p+0), "1.ep+0");
  EXPECT_EQ(fmt(zmij::chars_format::hex, 0, 1.5), "2p+0");
  // Subnormals keep the leading 0 and the minimum exponent when rounded.
  EXPECT_EQ(fmt(zmij::chars_format::hex, 0, 0x0.8p-1022), "0p-1022");
  EXPECT_EQ(fmt(zmij::chars_format::hex, 1,
                std::numeric_limits<double>::min() -
                    std::numeric_limits<double>::denorm_min()),
            "1.0p-1022");
  EXPECT_EQ(fmt(zmij::chars_format::hex, 6,
                std::numeric_limits<double>::infinity()),
            "inf");
  EXPECT_EQ(fmt(zmij::chars_format::hex, 6,
                -std::numeric_limits<double>::quiet_NaN()),
            "-nan");

  // Format without precision writes the shortest round-tripping form.
  auto shortest = [&](zmij::chars_format f, double value) {
    auto r = zmij::to_chars(buffer, buffer + sizeof(buffer), value, f);
    EXPECT_EQ(r.ec, std::errc());
    return std::string(buffer, r.ptr);
  };
  EXPECT_EQ(shortest(zmij::chars_format::hex, 1.5), "1.8p+0");
  EXPECT_EQ(shortest(zmij::chars_format::scientific, 1.5), "1.5e+00");
  EXPECT_EQ(shortest(zmij::chars_format::fixed, 1.5), "1.5");
  // 2^-24 is 5.9604644775390625e-08; rounding that to 23 places gives
  // ...062, which reads back as a different double. The shortest is ...063.
  EXPECT_EQ(shortest(zmij::chars_format::fixed, 0x1p-24),
            "0.00000005960464477539063");
  for (int e = -1074; e <= 1023; ++e) {
    double value = std::ldexp(1.0, e);
    EXPECT_EQ(
        strtod(shortest(zmij::chars_format::fixed, value).c_str(), nullptr),
        value)
        << "e=" << e;
  }

  // `general` without precision follows the printf %g rule with the precision
  // set to the shortest significant-digit count, as the standard requires:
  // fixed when the leading exponent is in [-4, num_sig), else scientific. Some
  // libc++ builds instead apply %g's default precision of 6, so std::to_chars
  // there disagrees, e.g. printing "100" and "1.234567e+06" for these cases.
  EXPECT_EQ(shortest(zmij::chars_format::general, 100.0), "1e+02");
  EXPECT_EQ(shortest(zmij::chars_format::general, 1234567.0), "1234567");
  EXPECT_EQ(shortest(zmij::chars_format::general, 0.0001), "0.0001");
  EXPECT_EQ(shortest(zmij::chars_format::general, 1.5), "1.5");
  EXPECT_EQ(shortest(zmij::chars_format::general, -65.61361699999998),
            "-65.61361699999998");
  EXPECT_EQ(shortest(zmij::chars_format::scientific, 1.0000000000000002),
            "1.0000000000000002e+00");
  EXPECT_EQ(shortest(zmij::chars_format::scientific, 19.9), "1.99e+01");
  auto denorm_min = std::numeric_limits<double>::denorm_min();
  EXPECT_EQ(shortest(zmij::chars_format::general, denorm_min), "5e-324");
  EXPECT_EQ(shortest(zmij::chars_format::general, denorm_min * 123),
            "6.1e-322");

  // Output too small: truncated result, ptr == last, value_too_large.
  char small[8];
  memset(small, '?', sizeof(small));
  auto result =
      zmij::to_chars(small, small + 3, 1234.5678, zmij::chars_format::fixed, 2);
  EXPECT_EQ(result.ec, std::errc::value_too_large);
  EXPECT_EQ(result.ptr, small + 3);
  EXPECT_EQ(std::string(small, 3), "123");  // "1234.57" truncated to 3 chars
}

// Precision beyond the fast-path limit routes through the exact big-integer
// writer and still matches printf, with truncation reported as before.
TEST(double_test, to_chars_large_precision) {
  char buf[512], ref[512];
  auto check = [&](zmij::chars_format f, char conv, int precision,
                   double value) {
    auto r = zmij::to_chars(buf, buf + sizeof(buf), value, f, precision);
    EXPECT_EQ(r.ec, std::errc());
    char spec[16];
    snprintf(spec, sizeof(spec), "%%.%d%c", precision, conv);
    snprintf(ref, sizeof(ref), spec, value);
    EXPECT_EQ(std::string(buf, r.ptr), std::string(ref))
        << conv << " precision=" << precision << " value=" << value;
  };
  for (double value : {1.5, 0.1, 1234.5678, 6.62607015e-34, 1e300}) {
    check(zmij::chars_format::scientific, 'e', 30, value);
    check(zmij::chars_format::fixed, 'f', 25, value);
    check(zmij::chars_format::general, 'g', 30, value);
  }

  // Truncation past the fast path still fills the output and reports overflow.
  char small[5];
  memset(small, '?', sizeof(small));
  auto r = zmij::to_chars(small, small + sizeof(small), 1.5,
                          zmij::chars_format::scientific, 30);
  EXPECT_EQ(r.ec, std::errc::value_too_large);
  EXPECT_EQ(r.ptr, small + sizeof(small));
  EXPECT_EQ(std::string(small, sizeof(small)), "1.500");

  // A hex precision near INT_MAX doesn't overflow the digit count.
  r = zmij::to_chars(small, small + sizeof(small), 1.5,
                     zmij::chars_format::hex, std::numeric_limits<int>::max());
  EXPECT_EQ(r.ec, std::errc::value_too_large);
  EXPECT_EQ(std::string(small, sizeof(small)), "1.800");
}

#endif  // !ZMIJ_C

TEST(double_test, to_decimal) {
  auto dec = zmij::to_decimal(6.62607015e-34);
  EXPECT_EQ(dec.sig, 66260701500000000);
  EXPECT_EQ(dec.exp, -50);
  EXPECT_EQ(dec.negative, false);

  dec = zmij::to_decimal(-6.62607015e-34);
  EXPECT_EQ(dec.sig, 66260701500000000);
  EXPECT_EQ(dec.exp, -50);
  EXPECT_EQ(dec.negative, true);

  dec = zmij::to_decimal(-0.0);
  EXPECT_EQ(dec.sig, 0);
  EXPECT_EQ(dec.exp, 0);
  EXPECT_EQ(dec.negative, true);

  uint32_t garlic = 0;
  memcpy(&garlic, "🧄", 4);
  uint64_t bits = 0x7FF0000000000000 | garlic;
  double garlic_nan = 0;
  memcpy(&garlic_nan, &bits, sizeof(bits));
  dec = zmij::to_decimal(garlic_nan);
  EXPECT_EQ(dec.sig, garlic);
}

TEST(double_test, write_precision) {
  EXPECT_EQ(to_scientific(1.5, 1), "1.5e+00");
  EXPECT_EQ(to_scientific(1.0, 0), "1e+00");       // no point when precision 0
  EXPECT_EQ(to_scientific(0.0, 4), "0.0000e+00");  // zero
  EXPECT_EQ(to_scientific(std::numeric_limits<double>::infinity(), 2), "inf");

  // Overshoot: values >= 10 still normalize to a single leading digit.
  EXPECT_EQ(to_scientific(12.0, 1), "1.2e+01");
  EXPECT_EQ(to_scientific(123.0, 2), "1.23e+02");
  EXPECT_EQ(to_scientific(12345.678, 2), "1.23e+04");

  // Carry: rounding 9...9 up rolls into a new leading digit.
  EXPECT_EQ(to_scientific(9.99, 1), "1.0e+01");
  EXPECT_EQ(to_scientific(99.9, 1), "1.0e+02");

  // Round half-to-even.
  EXPECT_EQ(to_scientific(0.125, 1), "1.2e-01");  // 1.25 -> 1.2
  EXPECT_EQ(to_scientific(2.5, 0), "2e+00");      // -> 2 (even)
  EXPECT_EQ(to_scientific(3.5, 0), "4e+00");      // -> 4 (even)

  // Sign is carried through.
  EXPECT_EQ(to_scientific(-9.99, 1), "-1.0e+01");

  // Subnormals take a separate normalization path, so check both boundaries
  // (smallest and largest) at low and full precision.
  EXPECT_EQ(to_scientific(5e-324, 0), "5e-324");    // DBL_TRUE_MIN
  EXPECT_EQ(to_scientific(-5e-324, 0), "-5e-324");  // sign preserved
  // Smallest subnormal at full precision (exercises the widened table top).
  EXPECT_EQ(to_scientific(5e-324, 17), "4.94065645841246544e-324");
  // Largest subnormal, round-tripped at full precision.
  EXPECT_EQ(to_scientific(2.2250738585072009e-308, 16),
            "2.2250738585072009e-308");
  EXPECT_EQ(to_scientific(2.2250738585072009e-308, 5), "2.22507e-308");

  // Large values at low precision reach the low end of the table.
  EXPECT_EQ(to_scientific(1.7976931348623157e308, 0), "2e+308");  // DBL_MAX
  EXPECT_EQ(to_scientific(1.7976931348623157e308, 1), "1.8e+308");

  // Full-precision round trip.
  EXPECT_EQ(to_scientific(6.62607015e-34, 8), "6.62607015e-34");
}

TEST(double_test, write_fixed) {
  EXPECT_EQ(to_fixed(1.5, 2), "1.50");
  EXPECT_EQ(to_fixed(0.5, 0), "0");  // round half to even
  EXPECT_EQ(to_fixed(std::nextafter(0.5, 1.0), 0), "1");
  EXPECT_EQ(to_fixed(1.25, 1), "1.2");
  EXPECT_EQ(to_fixed(std::nextafter(1.25, 2.0), 1), "1.3");
  EXPECT_EQ(to_fixed(9.99, 1), "10.0");  // carry

  char buf[zmij::buffer_sizes<double>::fixed + 1], ref[sizeof(buf)];
  memset(buf, '?', sizeof(buf));
  double value = -std::numeric_limits<double>::max();
  char* end =
      zmij::write_fixed(buf, zmij::buffer_sizes<double>::fixed, value, 18).out;
  snprintf(ref, sizeof(ref), "%.18f", value);
  EXPECT_EQ(std::string(buf, end), std::string(ref));
  EXPECT_EQ(end, buf + zmij::buffer_sizes<double>::fixed);
  EXPECT_EQ(buf[zmij::buffer_sizes<double>::fixed], '?');
}

TEST(double_test, write_fixed_exponents) {
  // From values that round to zero to ones with more than 18 digits.
  for (int exp = -70; exp <= 70; ++exp) {
    double power = std::ldexp(1.0, exp);
    for (double value : {std::nextafter(power, 0.0), power,
                         std::nextafter(power, 2 * power), 1.5 * power}) {
      for (int precision = 0; precision <= 18; ++precision) {
        char expected[64];
        snprintf(expected, sizeof(expected), "%.*f", precision, value);
        EXPECT_EQ(to_fixed(value, precision), expected)
            << "value=" << value << " precision=" << precision;
      }
    }
  }
}

TEST(double_test, negative_precision) {
  // Pass the same negative/zero precision to printf, which defaults it to 6
  // (and treats 0 as 1 for %g), and check we produce identical output.
  double value = 1234.5678;
  char buf[64], ref[64];
  char* end = zmij::write_scientific(buf, sizeof(buf), value, -1).out;
  snprintf(ref, sizeof(ref), "%.*e", -1, value);
  EXPECT_EQ(std::string(buf, end), ref);
  end = zmij::write_fixed(buf, sizeof(buf), value, -5).out;
  snprintf(ref, sizeof(ref), "%.*f", -5, value);
  EXPECT_EQ(std::string(buf, end), ref);
  end = zmij::write_general(buf, sizeof(buf), value, -1).out;
  snprintf(ref, sizeof(ref), "%.*g", -1, value);
  EXPECT_EQ(std::string(buf, end), ref);
  end = zmij::write_general(buf, sizeof(buf), value, 0).out;
  snprintf(ref, sizeof(ref), "%.*g", 0, value);
  EXPECT_EQ(std::string(buf, end), ref);
}

TEST(double_test, write_precision_irregular) {
  for (uint64_t exp = 1; exp <= 2046; ++exp) {
    uint64_t bits = exp << 52;
    double value = 0;
    memcpy(&value, &bits, sizeof(double));
    for (int precision = 0; precision <= 18; ++precision) {
      char expected[32];
      snprintf(expected, sizeof(expected), "%.*e", precision, value);
      EXPECT_EQ(to_scientific(value, precision), expected)
          << "value=" << value << " precision=" << precision;
    }
  }
}

// Big precision (> 18) routes write_scientific, write_general, and write_fixed
// through write_big; all must match printf's %e, %g, and %f.
TEST(double_test, write_big) {
  auto check = [](double value, int precision) {
    char buf[1200], ref[1200];
    char* end = zmij::write_scientific(buf, sizeof(buf), value, precision).out;
    snprintf(ref, sizeof(ref), "%.*e", precision, value);
    EXPECT_EQ(std::string(buf, end), std::string(ref))
        << "scientific value=" << value << " precision=" << precision;
    end = zmij::write_general(buf, sizeof(buf), value, precision).out;
    snprintf(ref, sizeof(ref), "%.*g", precision, value);
    EXPECT_EQ(std::string(buf, end), std::string(ref))
        << "general value=" << value << " precision=" << precision;
    end = zmij::write_fixed(buf, sizeof(buf), value, precision).out;
    snprintf(ref, sizeof(ref), "%.*f", precision, value);
    EXPECT_EQ(std::string(buf, end), std::string(ref))
        << "fixed value=" << value << " precision=" << precision;
  };
  const double values[] = {1.0,
                           2.0,
                           0.1,
                           0.5,
                           1.5,
                           1.25,
                           3.141592653589793,
                           1234.5678,
                           1e300,
                           1e-300,
                           9.999999999999999e22,
                           9.6e-19,  // %.19f keeps one digit, 9, and carries
                           1.7976931348623157e308,   // DBL_MAX
                           2.2250738585072014e-308,  // smallest normal
                           5e-324};                  // smallest subnormal
  for (double value : values) {
    for (int precision : {19, 20, 25, 30, 40, 60, 100, 300, 767, 800}) {
      check(value, precision);
      check(-value, precision);
    }
  }
}

// An undersized buffer truncates the big-precision result without overrunning.
TEST(double_test, write_big_truncated) {
  char buf[8];
  memset(buf, '?', sizeof(buf));
  char* end = zmij::write_scientific(buf, 5, 1.5, 30).out;
  EXPECT_EQ(std::string(buf, end), "1.500");  // first 5 of 1.500...e+00
  EXPECT_EQ(end, buf + 5);
  EXPECT_EQ(buf[5], '?');  // no overrun past the requested size

  memset(buf, '?', sizeof(buf));
  end = zmij::write_general(buf, 5, 0.1, 30).out;
  EXPECT_EQ(std::string(buf, end), "0.100");  // first 5 of 0.10000...
  EXPECT_EQ(end, buf + 5);
  EXPECT_EQ(buf[5], '?');

  memset(buf, '?', sizeof(buf));
  end = zmij::write_fixed(buf, 5, 1.5, 30).out;
  EXPECT_EQ(std::string(buf, end), "1.500");  // first 5 of 1.5000...
  EXPECT_EQ(end, buf + 5);
  EXPECT_EQ(buf[5], '?');

  // A precision near INT_MAX doesn't overflow the digit count.
  const int max_int = std::numeric_limits<int>::max();
  auto result = zmij::write_scientific(buf, 5, 1.5, max_int);
  EXPECT_EQ(std::string(buf, result.out), "1.500");
  // "1.", max_int digits and "e+00"
  if (!ZMIJ_C) EXPECT_EQ(result.size, size_t(max_int) + 6);
  result = zmij::write_fixed(buf, 5, 1e300, max_int);
  EXPECT_EQ(std::string(buf, result.out), "10000");
  // 301 digits, a point and max_int digits
  if (!ZMIJ_C) EXPECT_EQ(result.size, size_t(max_int) + 302);
}

#if !ZMIJ_C
// write_big with zero fractional digits must not emit a trailing decimal point,
// including on carry (e.g. 9.5 -> 1e+01). This path is only reachable directly,
// since the public API routes low precision through the shortest writers.
TEST(double_test, write_big_no_point) {
  char buf[32], ref[32];
  for (double value : {1.0, 2.5, 9.5, 12.5, 0.5, 1e300, 5e-324}) {
    for (int precision : {0, 1, 2}) {
      size_t len = zmij::detail::write_big(buf, sizeof(buf), value, precision,
                                           zmij::format::scientific);
      snprintf(ref, sizeof(ref), "%.*e", precision, value);
      EXPECT_EQ(std::string(buf, len), std::string(ref))
          << "value=" << value << " precision=" << precision;
    }
  }
}

// write_big returns the full would-be length, even when the output is
// truncated, so callers can detect insufficient space.
TEST(double_test, write_big_reports_true_length) {
  // 1.5 with 30 fractional digits in scientific is
  // "1." + 30 fractional digits + "e+00" = 36 characters.
  const size_t expected = 36;

  char buf[64];
  size_t full = zmij::detail::write_big(buf, sizeof(buf), 1.5, 30,
                                        zmij::format::scientific);
  EXPECT_EQ(full, expected);  // fit exactly, no truncation

  // Undersized buffer: the output is truncated to the first 5 chars, but the
  // returned length is the full size that would have been needed.
  char small[8];
  memset(small, '?', sizeof(small));
  size_t needed =
      zmij::detail::write_big(small, 5, 1.5, 30, zmij::format::scientific);
  EXPECT_EQ(std::string(small, 5), "1.500");  // first 5 chars only
  EXPECT_EQ(small[5], '?');                   // no overrun past the capacity
  EXPECT_EQ(needed, expected);                // true length, > capacity
}

#if defined(__cpp_lib_is_constant_evaluated) && ZMIJ_USE_CONSTEXPR
// Precision formatting is usable in constant evaluation.
constexpr auto general_equals(double value, int precision, const char* expected)
    -> bool {
  char buf[64] = {};
  char* end = zmij::write_general(buf, sizeof(buf), value, precision).out;
  int i = 0;
  for (; buf + i != end; ++i) {
    if (buf[i] != expected[i]) return false;
  }
  return expected[i] == '\0';
}
static_assert(general_equals(1e23, 21, "9.99999999999999916114e+22"), "");

// Truncated writes report the full length in constant evaluation.
constexpr auto reports_full_size() -> bool {
  char buf[4] = {};
  auto shortest = zmij::write(buf, sizeof(buf), -1.25);
  if (shortest.out != buf + 4 || shortest.size != 5) return false;
  auto hex = zmij::write_hex(buf, sizeof(buf), -1.5);
  return hex.out == buf + 4 && hex.size == 9;
}
static_assert(reports_full_size(), "");
#endif

#if ZMIJ_USE_LONG_DOUBLE
TEST(long_double_test, to_decimal) {
  using limits = std::numeric_limits<long double>;

  auto dec = zmij::to_decimal(-0.0L);
  EXPECT_EQ(dec.sig, decltype(dec.sig)(0));
  EXPECT_EQ(dec.exp, 0);
  EXPECT_TRUE(dec.negative);

  dec = zmij::to_decimal(limits::infinity());
  EXPECT_EQ(dec.exp, zmij::nonfinite_exp);
  EXPECT_EQ(dec.sig, decltype(dec.sig)(0));
  EXPECT_FALSE(dec.negative);

  dec = zmij::to_decimal(limits::quiet_NaN());
  EXPECT_EQ(dec.exp, zmij::nonfinite_exp);
  EXPECT_NE(dec.sig, decltype(dec.sig)(0));

  // The 128-bit significand has no division operator in the portable fallback,
  // so reconstruct the value only when uint128_t is the native __int128.
#  if ZMIJ_USE_INT128
  for (long double value : {1.5L, -2.5L, 3.14159265358979323846L, 1e300L,
                            limits::denorm_min(), limits::max()}) {
    dec = zmij::to_decimal(value);
    char digits[64];
    char* d = digits + sizeof(digits);
    auto sig = dec.sig;
    if (sig == 0) *--d = '0';
    for (; sig != 0; sig /= 10) *--d = char('0' + int(sig % 10));
    std::string s = dec.negative ? "-" : "";
    s.append(d, digits + sizeof(digits) - d);
    s += "e" + std::to_string(dec.exp);
    EXPECT_EQ(strtold(s.c_str(), nullptr), value) << "s=" << s;
  }
#  endif
}

// Use double-exact values (plain double literals) so the expected output is the
// same whether long double is the x87 80-bit, IEEE binary128 or double format,
// keeping the test portable across platforms.
TEST(long_double_test, write_scientific) {
  char buf[80], ref[80];
  for (long double value : {1.5, 0.0, 1e300, 5e-324}) {
    for (int precision : {-1, 0, 6, 20}) {
      char* end =
          zmij::write_scientific(buf, sizeof(buf), value, precision).out;
      snprintf(ref, sizeof(ref), "%.*Le", precision < 0 ? 6 : precision, value);
      EXPECT_EQ(std::string(buf, end), std::string(ref))
          << "value=" << double(value) << " precision=" << precision;
    }
  }
}

TEST(long_double_test, write_general) {
  char buf[360], ref[360];
  for (long double value : {1.5, 0.0, 123456.0, 1e300, 5e-324}) {
    for (int precision : {-1, 0, 1, 6, 20}) {
      char* end = zmij::write_general(buf, sizeof(buf), value, precision).out;
      int p = precision < 0 ? 6 : precision;
      snprintf(ref, sizeof(ref), "%.*Lg", p, value);
      EXPECT_EQ(std::string(buf, end), std::string(ref))
          << "value=" << double(value) << " precision=" << precision;
    }
  }
}

TEST(long_double_test, write_fixed) {
  char buf[360], ref[360];
  for (long double value : {1.5, 0.0, 123456.0, 5e-324}) {
    for (int precision : {-1, 0, 6, 20}) {
      char* end = zmij::write_fixed(buf, sizeof(buf), value, precision).out;
      snprintf(ref, sizeof(ref), "%.*Lf", precision < 0 ? 6 : precision, value);
      EXPECT_EQ(std::string(buf, end), std::string(ref))
          << "value=" << double(value) << " precision=" << precision;
    }
  }
}

// Exercise the actual extended-precision path (x87 80-bit / IEEE binary128)
// with values carrying more precision and range than double. snprintf's %L
// output is the oracle, so the test also holds where long double is just
// double.
TEST(long_double_test, extended) {
  char buf[8192], ref[8192];
  long double values[] = {
      3.14159265358979323846264338327950288L,  // pi beyond double precision
      1.0L + 0x1p-60L,  // differs from 1.0 only when extended
      1.23456789012345678901234567890123L,             // 33 significant digits
      std::numeric_limits<long double>::max(),         // extreme range
      std::numeric_limits<long double>::denorm_min(),  // smallest subnormal
  };
  for (long double value : values) {
    for (int precision : {-1, 0, 1, 20, 40}) {
      int p = precision < 0 ? 6 : precision;
      char* end =
          zmij::write_scientific(buf, sizeof(buf), value, precision).out;
      snprintf(ref, sizeof(ref), "%.*Le", p, value);
      EXPECT_EQ(std::string(buf, end), std::string(ref))
          << "scientific value=" << value << " precision=" << precision;
      end = zmij::write_fixed(buf, sizeof(buf), value, precision).out;
      snprintf(ref, sizeof(ref), "%.*Lf", p, value);
      EXPECT_EQ(std::string(buf, end), std::string(ref))
          << "fixed value=" << value << " precision=" << precision;
      end = zmij::write_general(buf, sizeof(buf), value, precision).out;
      snprintf(ref, sizeof(ref), "%.*Lg", p, value);
      EXPECT_EQ(std::string(buf, end), std::string(ref))
          << "general value=" << value << " precision=" << precision;
    }
  }
}

// Shortest to_chars for long double must match write and report truncation.
TEST(long_double_test, to_chars) {
  char buf[64], ref[64];
  for (long double value : {1.5L, 0.0L, 1e300L, 5e-324L}) {
    auto r = zmij::to_chars(buf, buf + sizeof(buf), value);
    char* end = zmij::write(ref, sizeof(ref), value).out;
    EXPECT_EQ(r.ec, std::errc());
    EXPECT_EQ(std::string(buf, r.ptr), std::string(ref, end))
        << "value=" << double(value);
  }

  if (LDBL_MANT_DIG != DBL_MANT_DIG) {
    // An extended value drives write_big (shortest) not the double path.
    long double extended = 1.0L + 0x1p-63L;
    auto r = zmij::to_chars(buf, buf + sizeof(buf), extended);
    char* end = zmij::write(ref, sizeof(ref), extended).out;
    EXPECT_EQ(r.ec, std::errc());
    EXPECT_EQ(std::string(buf, r.ptr), std::string(ref, end));
  }

  // Too small: truncated output, ptr == last, value_too_large.
  char small[3] = {'?', '?', '?'};
  auto result = zmij::to_chars(small, small + 2, 1.25L);
  EXPECT_EQ(result.ec, std::errc::value_too_large);
  EXPECT_EQ(result.ptr, small + 2);
  EXPECT_EQ(std::string(small, sizeof(small)), "1.?");
}

// to_chars with a format and precision matches printf's %L across formats and
// precisions (including beyond the fast path) and reports truncation.
TEST(long_double_test, to_chars_format) {
  char buf[8192], ref[8192];
  auto check = [&](zmij::chars_format f, char conv, int precision,
                   long double value) {
    auto r = zmij::to_chars(buf, buf + sizeof(buf), value, f, precision);
    EXPECT_EQ(r.ec, std::errc());
    char spec[16];
    snprintf(spec, sizeof(spec), "%%.%dL%c", precision, conv);
    snprintf(ref, sizeof(ref), spec, value);
    EXPECT_EQ(std::string(buf, r.ptr), std::string(ref))
        << conv << " precision=" << precision << " value=" << double(value);
  };
  long double values[] = {
      1.5L, 0.0L, 1234.5678L, 1e300L,
      3.14159265358979323846264338327950288L,  // beyond double precision
      1.0L + 0x1p-60L,                          // differs from 1.0 if extended
  };
  for (long double value : values) {
    for (int precision : {0, 6, 20, 40}) {
      check(zmij::chars_format::scientific, 'e', precision, value);
      check(zmij::chars_format::fixed, 'f', precision, value);
      check(zmij::chars_format::general, 'g', precision, value);
    }
  }

  // `hex` writes `precision` fractional hex digits (no 0x prefix); a negative
  // precision selects the shortest form. Not compared to %La: glibc's 80-bit
  // %La uses a different form.
  auto hex = [&](int precision, long double value) {
    auto r = zmij::to_chars(buf, buf + sizeof(buf), value,
                            zmij::chars_format::hex, precision);
    EXPECT_EQ(r.ec, std::errc());
    return std::string(buf, r.ptr);
  };
  EXPECT_EQ(hex(10, 1.5L), "1.8000000000p+0");
  EXPECT_EQ(hex(0, 1024.0L), "1p+10");
  EXPECT_EQ(hex(-1, 1.5L), "1.8p+0");  // shortest
  EXPECT_EQ(hex(0, 1.9L), "2p+0");     // carry into the leading digit
  if (LDBL_MANT_DIG == 64) {
    EXPECT_EQ(hex(-1, std::numeric_limits<long double>::denorm_min()),
              "0.0000000000000002p-16382");
  } else if (LDBL_MANT_DIG == 113) {
    EXPECT_EQ(hex(-1, std::numeric_limits<long double>::denorm_min()),
              "0.0000000000000000000000000001p-16382");
  }

  // Format without precision writes the shortest round-tripping form (same %g
  // rule as double; see double_test.to_chars_format).
  auto shortest = [&](zmij::chars_format f, long double value) {
    auto s = zmij::to_chars(buf, buf + sizeof(buf), value, f);
    EXPECT_EQ(s.ec, std::errc());
    return std::string(buf, s.ptr);
  };
  EXPECT_EQ(shortest(zmij::chars_format::hex, 1.5L), "1.8p+0");
  EXPECT_EQ(shortest(zmij::chars_format::scientific, 1.5L), "1.5e+00");
  EXPECT_EQ(shortest(zmij::chars_format::fixed, 0.0001L), "0.0001");
  for (int e = -1100; e <= 1100; ++e) {
    long double value = std::ldexp(1.0L, e);
    EXPECT_EQ(
        strtold(shortest(zmij::chars_format::fixed, value).c_str(), nullptr),
        value)
        << "e=" << e;
  }
  EXPECT_EQ(shortest(zmij::chars_format::general, 100.0L), "1e+02");
  EXPECT_EQ(shortest(zmij::chars_format::general, 1234567.0L), "1234567");

  if (LDBL_MANT_DIG != DBL_MANT_DIG) {
    // An extended value drives to_decimal_big; each format must round-trip.
    long double extended = 1.0L + 0x1p-63L;
    for (zmij::chars_format f :
         {zmij::chars_format::scientific, zmij::chars_format::fixed,
          zmij::chars_format::general})
      EXPECT_EQ(strtold(shortest(f, extended).c_str(), nullptr), extended);
  }

  // Too small: truncated result, ptr == last, value_too_large.
  char small[5];
  memset(small, '?', sizeof(small));
  auto r = zmij::to_chars(small, small + sizeof(small), 1.5L,
                          zmij::chars_format::scientific, 30);
  EXPECT_EQ(r.ec, std::errc::value_too_large);
  EXPECT_EQ(r.ptr, small + sizeof(small));
  EXPECT_EQ(std::string(small, sizeof(small)), "1.500");
}

// Number of significant decimal digits in a shortest-formatted string.
static int count_sig_digits(const std::string& s) {
  size_t e = s.find_first_of("eE");
  std::string m = s.substr(0, e == std::string::npos ? s.size() : e);
  std::string d;
  for (char c : m)
    if (c >= '0' && c <= '9') d += c;
  size_t first = d.find_first_not_of('0');
  if (first == std::string::npos) return 1;  // the value 0
  size_t last = d.find_last_not_of('0');
  return int(last - first + 1);
}

// Exercises the extended-precision shortest path: every output must round-trip
// through strtold, and dropping a significant digit must break the round-trip
// (minimality). Uses random full-width significands not exactly representable
// as double, so it drives write_big (shortest) rather than the double fast
// path.
TEST(long_double_test, write_shortest) {
  if (LDBL_MANT_DIG == DBL_MANT_DIG)
    GTEST_SKIP() << "long double is double; no extended path";
  auto check = [](long double value) {
    char buf[zmij::long_double_buffer_size + 1];
    memset(buf, '?', sizeof(buf));
    char* end = zmij::write(buf + 1, sizeof(buf) - 1, value).out;
    ASSERT_EQ(buf[0], '?') << "buffer underrun";
    std::string s(buf + 1, end);
    EXPECT_EQ(strtold(s.c_str(), nullptr), value) << "roundtrip " << s;
    int digits = count_sig_digits(s);
    if (digits > 1) {  // a shorter decimal must not round-trip
      char ref[64];
      snprintf(ref, sizeof(ref), "%.*Le", digits - 2, value);
      EXPECT_NE(strtold(ref, nullptr), value) << "not minimal " << s;
    }
  };

  long double edges[] = {
      3.14159265358979323846264338327950288L,
      1.0L + 0x1p-63L,
      1.23456789012345678901234567890123L,
      std::numeric_limits<long double>::max(),
      std::numeric_limits<long double>::min(),
      std::numeric_limits<long double>::denorm_min(),
  };
  for (long double value : edges) {
    check(value);
    check(-value);
  }

  // Powers of two exercise the irregular (asymmetric-gap) path over the full
  // exponent range. A large one (2**13969 ~ 1.2246e4205) once produced a
  // non-minimal result: its wide ulp overflowed the 128-bit trim comparison.
  using lim = std::numeric_limits<long double>;
  for (int e = lim::min_exponent - lim::digits; e < lim::max_exponent; ++e) {
    long double value = std::ldexp(1.0L, e - 1);
    if (value == 0 || std::isinf(value)) continue;
    check(value);
    check(-value);
  }

  uint64_t state = 0x9e3779b97f4a7c15ull;
  auto next = [&state] {  // xorshift64
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  for (int i = 0; i < 200000; ++i) {
    long double sig = long_double(next());
    sig = sig * 0x1p64L + long_double(next());  // up to 128 significand bits
    int exp = int(next() % 30000) - 15000;
    long double value = std::ldexp(sig, exp - 128);
    if (value == 0 || std::isinf(value)) continue;
    check((next() & 1) ? value : -value);
  }

  // Regression (binary128): for this value v - half_ulp lands one nibble past
  // the trim boundary, yet the packed 124-bit comparison read c == half_ulp as
  // a tie and trimmed to even, dropping the last digit. The refined tie-break
  // keeps it. bin_sig = 0x00012caaef34c608080750fd906c8100, exponent -2266.
  if (LDBL_MANT_DIG == 113) {
    long double misround = long_double(0x00012caaef34c608ull) * 0x1p64L +
                           long_double(0x080750fd906c8100ull);
    misround = std::ldexp(misround, -2266);
    check(misround);
    check(-misround);
  }
}

// Double-exact values so the expected output is the same whether long double
// is x87 80-bit, IEEE binary128, or plain double. This is not compared against
// snprintf's %La: glibc's 80-bit %La uses a non-leading-1 form (e.g. "0xcp-3"
// for 1.5), whereas write_hex writes a leading 0x1 for normal values.
TEST(long_double_test, write_hex) {
  EXPECT_EQ(to_hex(1.5L), "0x1.8p+0");
  EXPECT_EQ(to_hex(-2.0L), "-0x1p+1");
  EXPECT_EQ(to_hex(0.5L), "0x1p-1");
  EXPECT_EQ(to_hex(0.0L), "0x0p+0");
  EXPECT_EQ(to_hex(1024.0L), "0x1p+10");
  EXPECT_EQ(to_hex(3.25L), "0x1.ap+1");
}

// The FPU reads an x87 pseudo-denormal (exponent field 0, integer bit set) as
// exponent 1, the same value as the normal encoding with that significand.
TEST(long_double_test, pseudo_denormal) {
  if (LDBL_MANT_DIG != 64) GTEST_SKIP() << "long double is not x87 80-bit";
  // -LDBL_MIN as a pseudo-denormal: significand 1 << 63, sign+exponent 0x8000.
  // Arithmetic would canonicalize it, and so would the optimizer if it could
  // see the bytes, so they are copied through volatile reads.
  volatile unsigned char bytes[16] = {0, 0, 0, 0, 0, 0, 0, 0x80, 0, 0x80};
  long double value;
  auto* p = reinterpret_cast<unsigned char*>(&value);
  for (size_t i = 0; i < sizeof(value); ++i) p[i] = bytes[i];
  char buf[zmij::long_double_buffer_size];
  EXPECT_EQ(std::string(buf, zmij::write(buf, sizeof(buf), value).out),
            "-3.3621031431120935063e-4932");
}
#endif  // ZMIJ_USE_LONG_DOUBLE

#endif  // !ZMIJ_C

TEST(float_test, write_general) {
  EXPECT_EQ(to_general(1.5f, 6), "1.5");
  EXPECT_EQ(to_general(0.0001f, 6), "0.0001");  // exp10 == -4 -> fixed
  EXPECT_EQ(to_general(0.00001f, 6), "1e-05");  // exp10 == -5 -> scientific
  EXPECT_EQ(to_general(-1.5f, 6), "-1.5");      // sign preserved
  EXPECT_EQ(to_general(std::numeric_limits<float>::denorm_min(), 1),
            "1e-45");  // subnormal path
}

TEST(double_test, write_general) {
  // Fixed range: decimal exponent in [-4, precision).
  EXPECT_EQ(to_general(1.5, 6), "1.5");
  EXPECT_EQ(to_general(100.0, 6), "100");
  EXPECT_EQ(to_general(123456.0, 6), "123456");
  EXPECT_EQ(to_general(0.0001, 6), "0.0001");  // exp10 == -4 -> fixed
  EXPECT_EQ(to_general(0.00001, 6), "1e-05");  // exp10 == -5 -> scientific
  EXPECT_EQ(to_general(1234567.0, 6),
            "1.23457e+06");  // exp10 == precision -> sci

  // Trailing zeros are trimmed, and the point with them.
  EXPECT_EQ(to_general(1.2000, 6), "1.2");
  EXPECT_EQ(to_general(1.0, 6), "1");
  EXPECT_EQ(to_general(1024.0, 6), "1024");

  // Zero and sign.
  EXPECT_EQ(to_general(0.0, 6), "0");
  EXPECT_EQ(to_general(-0.0, 6), "-0");
  EXPECT_EQ(to_general(-1.5, 6), "-1.5");

  // Rounding rolls into a new leading digit and bumps the format to scientific.
  EXPECT_EQ(to_general(999999.0, 5), "1e+06");

  // Specials.
  EXPECT_EQ(to_general(std::numeric_limits<double>::infinity(), 6), "inf");

  // Full-precision round trips.
  EXPECT_EQ(to_general(6.62607015e-34, 9), "6.62607015e-34");
  EXPECT_EQ(to_general(3.14159265358979, 15), "3.14159265358979");
}

TEST(double_test, write_general_irregular) {
  for (uint64_t exp = 1; exp <= 2046; ++exp) {
    uint64_t bits = exp << 52;
    double value = 0;
    memcpy(&value, &bits, sizeof(double));
    for (int precision = 1; precision <= 18; ++precision) {
      char expected[32];
      snprintf(expected, sizeof(expected), "%.*g", precision, value);
      EXPECT_EQ(to_general(value, precision), expected)
          << "value=" << value << " precision=" << precision;
    }
  }
}

TEST(float_test, write_hex) {
  EXPECT_EQ(to_hex(1.0f), "0x1p+0");
  EXPECT_EQ(to_hex(-3.5f), "-0x1.cp+1");
  EXPECT_EQ(to_hex(0.1f), "0x1.99999ap-4");
  EXPECT_EQ(to_hex(0.0f), "0x0p+0");
  EXPECT_EQ(to_hex(-0.0f), "-0x0p+0");
  EXPECT_EQ(to_hex(std::numeric_limits<float>::denorm_min()),
            "0x0.000002p-126");
  EXPECT_EQ(to_hex(-(std::numeric_limits<float>::min() -
                     std::numeric_limits<float>::denorm_min())),
            "-0x0.fffffep-126");
  EXPECT_EQ(to_hex(std::numeric_limits<float>::infinity()), "inf");
  EXPECT_EQ(to_hex(std::numeric_limits<float>::quiet_NaN()), "nan");
}

TEST(double_test, write_hex) {
  EXPECT_EQ(to_hex(1.0), "0x1p+0");
  EXPECT_EQ(to_hex(2.0), "0x1p+1");
  EXPECT_EQ(to_hex(0.5), "0x1p-1");
  EXPECT_EQ(to_hex(-1.5), "-0x1.8p+0");
  EXPECT_EQ(to_hex(0.0), "0x0p+0");
  EXPECT_EQ(to_hex(-0.0), "-0x0p+0");
  // Shortest form: trailing zero nibbles are dropped.
  EXPECT_EQ(to_hex(3.14159265358979), "0x1.921fb54442d11p+1");
  // Subnormals have a leading 0 and the minimum exponent, matching glibc's %a
  // and std::to_chars.
  EXPECT_EQ(to_hex(std::numeric_limits<double>::denorm_min()),
            "0x0.0000000000001p-1022");
  EXPECT_EQ(to_hex(-(std::numeric_limits<double>::min() -
                     std::numeric_limits<double>::denorm_min())),
            "-0x0.fffffffffffffp-1022");
  EXPECT_EQ(to_hex(std::numeric_limits<double>::infinity()), "inf");
  EXPECT_EQ(to_hex(std::numeric_limits<double>::quiet_NaN()), "nan");
}

TEST(double_test, write_hex_no_buffer) {
  // "-0x1.8p+0" truncated to the first 4 chars, end points past them.
  char buf[4];
  auto result = zmij::write_hex(buf, sizeof(buf), -1.5);
  EXPECT_EQ(std::string(buf, result.out), "-0x1");
  if (!ZMIJ_C) EXPECT_EQ(result.size, 9u);
}

#if !ZMIJ_C
namespace {

auto to_bits(double value) -> uint64_t {
  uint64_t bits = 0;
  memcpy(&bits, &value, sizeof(value));
  return bits;
}

auto from_bits(uint64_t bits) -> double {
  double value = 0;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

// Reads `s` into `value` and returns the number of characters read.
auto read(const std::string& s, double& value) -> size_t {
  return size_t(zmij::read(s.data(), s.data() + s.size(), value) - s.data());
}

auto read_bits(const std::string& s) -> uint64_t {
  double value = 0;
  read(s, value);
  return to_bits(value);
}

// Returns the exact decimal value of n * 2**exp, with a point.
auto to_exact_decimal(uint64_t n, int exp) -> std::string {
  std::vector<uint32_t> limbs;  // Little-endian base-10**9 digits.
  for (; n != 0; n /= 1000000000) limbs.push_back(uint32_t(n % 1000000000));
  auto mul = [&](uint32_t factor) {
    uint64_t carry = 0;
    for (uint32_t& limb : limbs) {
      uint64_t product = uint64_t(limb) * factor + carry;
      limb = uint32_t(product % 1000000000);
      carry = product / 1000000000;
    }
    for (; carry != 0; carry /= 1000000000)
      limbs.push_back(uint32_t(carry % 1000000000));
  };
  // n * 2**exp is n * 5**-exp * 10**exp for a negative exp.
  for (int i = exp; i > 0; i -= 29) mul(uint32_t(1) << (i < 29 ? i : 29));
  for (int i = -exp; i > 0; i -= 13) {
    uint32_t factor = 1;
    for (int j = 0; j < (i < 13 ? i : 13); ++j) factor *= 5;
    mul(factor);
  }
  std::string s = std::to_string(limbs.back());
  for (size_t i = limbs.size() - 1; i-- > 0;) {
    std::string limb = std::to_string(limbs[i]);
    s += std::string(9 - limb.size(), '0') + limb;
  }
  if (exp >= 0) return s + ".";
  size_t num_frac = size_t(-exp);
  if (s.size() <= num_frac) s.insert(0, num_frac + 1 - s.size(), '0');
  return s.insert(s.size() - num_frac, ".");
}

// Returns the midpoint between a nonnegative finite `bits` and the next double.
auto midpoint(uint64_t bits) -> std::string {
  uint64_t raw_exp = bits >> 52, sig = bits & ((uint64_t(1) << 52) - 1);
  int bin_exp = raw_exp == 0 ? -1074 : int(raw_exp) - 1075;
  if (raw_exp != 0) sig |= uint64_t(1) << 52;
  return to_exact_decimal(2 * sig + 1, bin_exp - 1);
}

// Returns the decimal `s` with a point minus one unit in its last place,
// followed by a 9.
auto just_below(std::string s) -> std::string {
  size_t i = s.size();
  while (s[--i] == '0' || s[i] == '.') {
    if (s[i] == '0') s[i] = '9';
  }
  --s[i];
  return s + "9";
}

}  // namespace

TEST(read_test, syntax) {
  struct test_case {
    const char* input;
    size_t end;
    double value;
  };
  double inf = std::numeric_limits<double>::infinity();
  double nan = std::numeric_limits<double>::quiet_NaN();
  test_case cases[] = {
      {"", 0, 42},          {"-", 0, 42},         {"+1", 0, 42},
      {".", 0, 42},         {"-.", 0, 42},        {"e5", 0, 42},
      {" 1", 0, 42},        {"1", 1, 1},          {"-1", 2, -1},
      {"-0", 2, -0.0},      {"007", 3, 7},        {".5", 2, 0.5},
      {"5.", 2, 5},         {"1.2.3", 3, 1.2},    {"1e5", 3, 1e5},
      {"1E+5", 4, 1e5},     {"1e-5", 4, 1e-5},    {"1e", 1, 1},
      {"1e+", 1, 1},        {"1ex", 1, 1},        {"1.5e+x", 3, 1.5},
      {"1 ", 1, 1},         {"0x10", 1, 0},       {"1,5", 1, 1},
      {"1e5.5", 3, 1e5},    {"inf", 3, inf},      {"-INF", 4, -inf},
      {"Infinity", 8, inf}, {"infinit", 3, inf},  {"in", 0, 42},
      {"+inf", 0, 42},      {"nan", 3, nan},      {"-NaN", 4, -nan},
      {"nan()", 5, nan},    {"nan(a_1)", 8, nan}, {"nan(", 3, nan},
      {"nan(a b)", 3, nan}, {"nan)", 3, nan},     {"na", 0, 42},
  };
  for (const test_case& c : cases) {
    double value = 42;
    EXPECT_EQ(read(c.input, value), c.end) << c.input;
    EXPECT_EQ(to_bits(value), to_bits(c.value)) << c.input;
  }
}

TEST(read_test, values) {
  struct test_case {
    const char* input;
    double value;
  };
  double inf = std::numeric_limits<double>::infinity();
  test_case cases[] = {
      {"0.1", 0.1},
      {"123456789012345678901234567890", 123456789012345678901234567890.0},
      {"9007199254740993", 9007199254740992.0},
      {"9007199254740995", 9007199254740996.0},
      {"90071992547409930e-1", 9007199254740992.0},
      {"3602879701896398e1", 36028797018963984.0},
      {"2.2250738585072011e-308", 2.2250738585072011e-308},
      {"4.9406564584124654e-324", 4.9406564584124654e-324},
      {"2.4703282292062327e-324", 0.0},
      {"2.4703282292062328e-324", 4.9406564584124654e-324},
      {"1.7976931348623158e308", 1.7976931348623157e308},
      {"1.7976931348623159e308", inf},
      {"1e309", inf},
      {"-1e400", -inf},
      {"1e-400", 0.0},
      {"-1e-400", -0.0},
      {"0e999999", 0.0},
      {"1e999999999999999999", inf},
      {"1e-999999999999999999", 0.0},
      {"0.0000001e7", 1.0},
  };
  for (const test_case& c : cases)
    EXPECT_EQ(read_bits(c.input), to_bits(c.value)) << c.input;
}

TEST(read_test, round_trip) {
  std::mt19937_64 rng(1);
  for (int i = 0; i < 100000; ++i) {
    uint64_t bits = rng() % 0x7ff0000000000000;
    double value = from_bits(bits);
    EXPECT_EQ(read_bits(to_shortest(value)), bits) << to_shortest(value);
    char buffer[32];
    snprintf(buffer, sizeof(buffer), "%.17g", value);
    EXPECT_EQ(read_bits(buffer), bits) << buffer;
  }
}

TEST(read_test, matches_strtod) {
  std::mt19937_64 rng(2);
  for (int i = 0; i < 100000; ++i) {
    // Mostly short significands, sometimes long ones that need truncation.
    int num_digits = int(rng() % 8 == 0 ? 1 + rng() % 1000 : 1 + rng() % 25);
    std::string s = rng() % 2 == 0 ? "" : "-";
    for (int j = 0; j < num_digits; ++j) s += char('0' + rng() % 10);
    s.insert(s.size() - rng() % (size_t(num_digits) + 1), ".");
    s += "e" + std::to_string(int(rng() % 700) - 350 - num_digits / 2);
    EXPECT_EQ(read_bits(s), to_bits(::strtod(s.c_str(), nullptr))) << s;
  }
}

TEST(read_test, midpoints) {
  std::mt19937_64 rng(3);
  std::vector<uint64_t> lower_bits;
  // Subnormals, the smallest normals, the largest finite and powers of two.
  for (uint64_t bits = 0; bits < 100; ++bits) lower_bits.push_back(bits);
  for (uint64_t bits = (uint64_t(1) << 52) - 50;
       bits < (uint64_t(1) << 52) + 50; ++bits)
    lower_bits.push_back(bits);
  for (uint64_t bits = 0x7fefffffffffffce; bits <= 0x7fefffffffffffff; ++bits)
    lower_bits.push_back(bits);
  for (uint64_t raw_exp = 1; raw_exp < 0x7ff; raw_exp += 7) {
    lower_bits.push_back(raw_exp << 52);
    lower_bits.push_back((raw_exp << 52) - 1);
  }
  for (int i = 0; i < 2000; ++i)
    lower_bits.push_back(rng() % 0x7fefffffffffffff);
  for (uint64_t lower : lower_bits) {
    std::string mid = midpoint(lower);
    uint64_t upper = lower + 1, even = (lower & 1) == 0 ? lower : upper;
    EXPECT_EQ(read_bits(mid), even) << mid;
    EXPECT_EQ(read_bits("-" + mid), even | (uint64_t(1) << 63)) << mid;
    EXPECT_EQ(read_bits(mid + "0000000000000000000001"), upper) << mid;
    EXPECT_EQ(read_bits(just_below(mid)), lower) << mid;
  }
}

TEST(read_test, rounding_mode) {
  std::mt19937_64 rng(4);
  std::vector<std::string> inputs = {"0.1",    "2.5",
                                     "1e23",   "9007199254740993",
                                     "1e-320", "1.7976931348623158e308"};
  for (int i = 0; i < 1000; ++i) {
    uint64_t bits = rng() % 0x7fefffffffffffff;
    char buffer[32];
    snprintf(buffer, sizeof(buffer), "%.*g", int(1 + rng() % 20),
             from_bits(bits));
    inputs.push_back(buffer);
    inputs.push_back(midpoint(bits));
  }
  std::vector<uint64_t> expected;
  for (const std::string& s : inputs) expected.push_back(read_bits(s));
  for (int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
    ASSERT_EQ(fesetround(mode), 0);
    std::vector<uint64_t> actual;
    for (const std::string& s : inputs) actual.push_back(read_bits(s));
    fesetround(FE_TONEAREST);
    EXPECT_EQ(actual, expected) << mode;
  }
}
#endif  // !ZMIJ_C

auto main(int argc, char** argv) -> int {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
