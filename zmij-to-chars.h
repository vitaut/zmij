// A double-to-string conversion library: https://github.com/vitaut/zmij/
//
// Copyright (c) 2025 - present, Victor Zverovich
// Distributed under the MIT license (see LICENSE) or alternatively
// the Boost Software License, Version 1.0.

#ifndef ZMIJ_TO_CHARS_H_
#define ZMIJ_TO_CHARS_H_

#include <stddef.h>  // size_t
#include <string.h>  // memcpy

#include <system_error>  // std::errc

#include "zmij.h"

namespace zmij {

/// Like std::to_chars_result, but available without C++17.
struct to_chars_result {
  char* ptr;
  std::errc ec;
};

/// Like std::chars_format, but available without C++17.
using chars_format = format;

namespace detail {

// Divides x by 10 in place and returns the remainder.
inline auto divmod10(uint64_t& x) noexcept -> uint64_t {
  uint64_t r = x % 10;
  x /= 10;
  return r;
}

// Removes trailing decimal zeros from `dec`, increasing its exponent so that
// sig * 10^exp is unchanged.
template <typename Sig>
inline void remove_trailing_zeros(dec_fp<Sig>& dec) noexcept {
  for (;;) {
    Sig q = dec.sig;
    if (q == Sig(0) || divmod10(q) != 0) break;
    dec.sig = q;
    ++dec.exp;
  }
}

// Returns the std::to_chars-style result of writing `size` chars into
// [`first`, `last`): the past-the-end pointer, or {last, value_too_large} if
// `size` exceeds the capacity and the output was truncated.
inline auto to_chars_end(char* first, char* last, size_t size)
    -> to_chars_result {
  if (size > size_t(last - first)) return {last, std::errc::value_too_large};
  return {first + size, {}};
}

// Copies the [`buffer`, `end`) result into [`first`, `last`), truncating to
// fit, and returns the to_chars_result (see to_chars_end).
inline auto copy_to_chars(char* first, char* last, const char* buffer,
                          const char* end) -> to_chars_result {
  size_t cap = size_t(last - first);
  size_t size = size_t(end - buffer);
  memcpy(first, buffer, size < cap ? size : cap);
  return to_chars_end(first, last, size);
}

// Writes `value` in hexadecimal floating-point notation (see write_hex) without
// the "0x" prefix, to match std::to_chars. A negative `precision` selects the
// shortest form; otherwise the fraction has exactly `precision` hex digits.
template <typename Float>
auto to_chars_hex(char* first, char* last, Float value, int precision)
    -> to_chars_result {
  size_t cap = size_t(last - first);
  size_t size = 0;
  if (precision >= 0) {
    size = write_hex(first, cap, value, precision, /*prefix=*/false);
  } else {
    char buffer[buffer_sizes<Float>::hex];
    size = size_t(write_hex(buffer, value, /*prefix=*/false) - buffer);
    memcpy(first, buffer, size < cap ? size : cap);
  }
  return to_chars_end(first, last, size);
}
inline auto to_chars_hex(char* first, char* last, float value, int precision)
    -> to_chars_result {
  return to_chars_hex(first, last, double(value), precision);
}

// Writes the significand right-aligned at end and returns its first digit.
// num_digits excludes trailing zeros. The full length is end - first.
template <typename Float>
inline auto write_significand(char* end, uint64_t value,
                              int& num_digits) noexcept -> char* {
  using traits = float_traits<Float>;
  constexpr uint64_t threshold =
      traits::num_bits == 32 ? uint64_t(1e8) : uint64_t(1e16);
  assert(value != 0 && value < threshold * 10);
  auto sig = typename traits::sig_type(value);
  unsigned last = unsigned(sig % 10);
  end[-1] = char('0' + last);
  if (sig < 10) {
    num_digits = 1;
    return end - 1;
  }
  char* first = end - traits::max_digits10;
  int hi_digits = write_padded_digits(first, sig / 10);
  char* trimmed_end = last ? end : first + hi_digits;
  // Normal significands usually have at most one leading zero in this field.
  first += sig < threshold;
  if ZMIJ_UNLIKELY (sig < threshold / 10) {
    while (*first == '0') ++first;
  }
  num_digits = int(trimmed_end - first);
  return first;
}

template <typename Float>
inline auto write_significand(char* end, uint128_t sig,
                              int& num_digits) noexcept -> char* {
  char* first = end;
  do {
    *--first = char('0' + int(divmod10(sig)));
  } while (sig != uint128_t(0));
  num_digits = int(end - first);
  while (num_digits > 1 && first[num_digits - 1] == '0') --num_digits;
  return first;
}

// Writes `value` in its shortest form to `buffer`, either always in scientific
// notation (e.g. 1.5e+00) or, for `general`, picking fixed or scientific per
// the printf %g rule. Requires buffer_sizes<Float>::scientific capacity and
// returns a pointer past the last character written.
template <typename Float>
auto to_chars(Float value, char* buffer, chars_format fmt) noexcept -> char* {
  bool general = fmt == chars_format::general;
  auto dec = zmij::to_decimal(value);
  if (dec.negative) *buffer++ = '-';
  if (dec.exp == nonfinite_exp) {
    memcpy(buffer, dec.sig != 0 ? "nan" : "inf", 3);
    return buffer + 3;
  }
  if (dec.sig == 0) {
    *buffer++ = '0';
    return general ? buffer : write_big_exp(buffer, 0);
  }

  char buf[40];  // long double's shortest form has up to 36 significant digits
  char* end = buf + sizeof(buf);
  int num_digits = 0;
  char* digits = write_significand<Float>(end, dec.sig, num_digits);
  // leading digit's decimal exponent
  int lead_exp = dec.exp + int(end - digits) - 1;

  // %g with precision = num_digits uses fixed notation when the leading
  // exponent is in [-4, num_digits), else scientific (per the standard).
  bool fixed = general && lead_exp >= -4 && lead_exp < num_digits;
  if (!fixed) {
    // Scientific: leading digit, then '.' and the remaining significant digits.
    *buffer++ = digits[0];
    if (num_digits > 1) {
      *buffer++ = '.';
      memcpy(buffer, digits + 1, size_t(num_digits - 1));
      buffer += num_digits - 1;
    }
    return write_big_exp(buffer, lead_exp);
  }

  // Fixed: integer part (or a single 0), then the fractional digits prefixed
  // with leading zeros for magnitudes below 1.
  int num_int_digits = lead_exp >= 0 ? lead_exp + 1 : 0;
  if (num_int_digits == 0) *buffer++ = '0';
  memcpy(buffer, digits, size_t(num_int_digits));
  buffer += num_int_digits;
  if (num_int_digits < num_digits) {
    *buffer++ = '.';
    for (int z = lead_exp; z < -1; ++z) *buffer++ = '0';
    memcpy(buffer, digits + num_int_digits,
           size_t(num_digits - num_int_digits));
    buffer += num_digits - num_int_digits;
  }
  return buffer;
}

template <typename Float>
auto to_chars(char* first, char* last, Float value, chars_format fmt,
              int precision) -> to_chars_result {
  // Match printf: a negative precision defaults to 6, and `general` uses at
  // least one significant digit.
  if (precision < 0)
    precision = 6;
  else if (precision == 0 && fmt == chars_format::general)
    precision = 1;
  size_t cap = size_t(last - first);

  // Scientific counts fractional digits, so 18 would need 19 significant.
  int max_precision = fmt == chars_format::scientific ? 17 : 18;
  if (precision > max_precision) {
    size_t size = write_big(first, cap, value, precision, fmt);
    return to_chars_end(first, last, size);
  }

  using bs = buffer_sizes<Float>;
  size_t max_size = fmt == chars_format::fixed ? bs::fixed : bs::scientific;
  char buffer[bs::fixed];
  char* dst = cap >= max_size ? first : buffer;
  char* end;
  if (fmt == chars_format::scientific)
    end = write_scientific(dst, value, precision + 1);
  else if (fmt == chars_format::fixed)
    end = write_fixed(dst, value, precision);
  else
    end = write_general(dst, value, precision);
  if (dst == first) return {end, {}};  // Wrote directly into the output.
  return copy_to_chars(first, last, buffer, end);
}

template <>
inline auto to_chars(char* first, char* last, long_double value,
                     chars_format fmt, int precision) -> to_chars_result {
  if (precision < 0)
    precision = 6;
  else if (precision == 0 && fmt == chars_format::general)
    precision = 1;
  size_t size = write_big(first, size_t(last - first), value, precision, fmt);
  if (size == 0) return {first, std::errc::not_enough_memory};
  return to_chars_end(first, last, size);
}

// Writes `value` in its shortest form in the given `fmt` to [`first`, `last`),
// like std::to_chars with a format but no precision.
template <typename Float>
auto to_chars(char* first, char* last, Float value, chars_format fmt)
    -> to_chars_result {
  if (fmt == chars_format::hex)
    return to_chars_hex(first, last, value, /*precision=*/-1);
  if (fmt == chars_format::fixed) {
    // An integral shortest form goes through the precision writer with no
    // fractional digits, which prints the exact integer part like
    // std::to_chars fixed.
    auto dec = zmij::to_decimal(value);
    int precision = 0;
    if (dec.exp != nonfinite_exp) {
      remove_trailing_zeros(dec);
      precision = dec.exp < 0 ? -dec.exp : 0;
    }
    if (precision == 0) return to_chars(first, last, value, fmt, precision);
    // Write the shortest digits themselves: rounding the exact value to
    // `precision` places can give a neighbor that doesn't round-trip when the
    // value is a power of two (e.g. 0x1p-24 would end in ...062, not ...063).
    char buf[40];
    char* end = buf + sizeof(buf);
    int num_digits = 0;
    const char* digits = write_significand<Float>(end, dec.sig, num_digits);
    int lead_exp = dec.exp + num_digits - 1;  // < num_digits - 1 here
    writer w = {first, last, 0};
    if (dec.negative) w.write('-');
    if (lead_exp < 0) w.write('0');
    for (int i = 0; i <= lead_exp; ++i) w.write(digits[i]);
    w.write('.');
    for (int z = lead_exp; z < -1; ++z) w.write('0');
    for (int i = lead_exp < 0 ? 0 : lead_exp + 1; i < num_digits; ++i)
      w.write(digits[i]);
    return to_chars_end(first, last, w.count);
  }
  size_t cap = size_t(last - first);
  char buffer[buffer_sizes<Float>::scientific];
  char* dst = cap >= sizeof(buffer) ? first : buffer;
  char* end = to_chars(value, dst, fmt);
  if (dst == first) return {end, {}};
  return copy_to_chars(first, last, buffer, end);
}

}  // namespace detail

/// Writes the shortest correctly rounded decimal representation of `value` to
/// [`first`, `last`), without a null terminator, like std::to_chars.
///
/// Returns:
/// - {ptr, std::errc()} on success, with ptr past the last character written;
/// - {last, std::errc::value_too_large} if the output does not fit, after
///   writing a truncated result to [`first`, `last`).
inline auto to_chars(char* first, char* last, float value) -> to_chars_result {
  char buffer[float_buffer_size];
  if (size_t(last - first) >= sizeof(buffer))
    return {detail::write(first, value), {}};
  return detail::copy_to_chars(first, last, buffer,
                               detail::write(buffer, value));
}
inline auto to_chars(char* first, char* last, double value) -> to_chars_result {
  char buffer[double_buffer_size];
  if (size_t(last - first) >= sizeof(buffer))
    return {detail::write(first, value), {}};
  return detail::copy_to_chars(first, last, buffer,
                               detail::write(buffer, value));
}
inline auto to_chars(char* first, char* last, long_double value)
    -> to_chars_result {
  if (LDBL_MANT_DIG == DBL_MANT_DIG)
    return to_chars(first, last, double(value));
  size_t size = detail::write_big(first, size_t(last - first), value);
  return detail::to_chars_end(first, last, size);
}

/// Writes the shortest representation of `value` in the given `fmt` to
/// [`first`, `last`), like std::to_chars with a format but no precision.
///
/// `hex` uses the shortest form without the 0x prefix, e.g. 1.8p+1.
///
/// `general` follows the printf %g rule with the precision set to the shortest
/// round-tripping number of significant digits, as the standard requires.
///
/// Returns:
/// - {ptr, std::errc()} on success, with ptr past the last character written;
/// - {last, std::errc::value_too_large} if the output does not fit, after
///   writing a truncated result to [`first`, `last`);
/// - {last, std::errc::not_enough_memory} on allocation failure (only possible
///   for `fixed` with an extended long double).
inline auto to_chars(char* first, char* last, float value, chars_format fmt)
    -> to_chars_result {
  return detail::to_chars(first, last, value, fmt);
}
inline auto to_chars(char* first, char* last, double value, chars_format fmt)
    -> to_chars_result {
  return detail::to_chars(first, last, value, fmt);
}
inline auto to_chars(char* first, char* last, long_double value,
                     chars_format fmt) -> to_chars_result {
  return detail::to_chars(first, last, value, fmt);
}

/// Writes `value` to [`first`, `last`) in the given `fmt` with `precision`
/// digits, like std::to_chars with a format and precision. `precision` counts
/// fractional digits for `fixed` and `scientific` and significant digits for
/// `general`, and fractional hex digits for `hex`. Matching printf, a negative
/// `precision` defaults to 6 and `general` treats 0 as 1; for `hex` a negative
/// `precision` selects the shortest form. `hex` omits the 0x prefix, e.g.
/// 1.8p+1.
///
/// Returns:
/// - {ptr, std::errc()} on success, with ptr past the last character written;
/// - {last, std::errc::value_too_large} if the output does not fit, after
///   writing a truncated result to [`first`, `last`).
inline auto to_chars(char* first, char* last, float value, chars_format fmt,
                     int precision) -> to_chars_result {
  return fmt == chars_format::hex
             ? detail::to_chars_hex(first, last, double(value), precision)
             : detail::to_chars(first, last, value, fmt, precision);
}
inline auto to_chars(char* first, char* last, double value, chars_format fmt,
                     int precision) -> to_chars_result {
  return fmt == chars_format::hex
             ? detail::to_chars_hex(first, last, value, precision)
             : detail::to_chars(first, last, value, fmt, precision);
}

/// Writes `value` to [`first`, `last`) in the given `fmt` with `precision`
/// digits, like std::to_chars with a format and precision. `precision` counts
/// fractional digits for `fixed` and `scientific` and significant digits for
/// `general`, and fractional hex digits for `hex`. Matching printf, a negative
/// `precision` defaults to 6 and `general` treats 0 as 1; for `hex` a negative
/// `precision` selects the shortest form. `hex` omits the 0x prefix, e.g.
/// 1.8p+1.
///
/// Returns:
/// - {ptr, std::errc()} on success, with ptr past the last character written;
/// - {last, std::errc::value_too_large} if the output does not fit, after
///   writing a truncated result to [`first`, `last`);
/// - {last, std::errc::not_enough_memory} on allocation failure (only possible
///   for an extended long double).
inline auto to_chars(char* first, char* last, long_double value,
                     chars_format fmt, int precision) -> to_chars_result {
  if (double(value) == value)
    return to_chars(first, last, double(value), fmt, precision);
  return fmt == chars_format::hex
             ? detail::to_chars_hex(first, last, value, precision)
             : detail::to_chars(first, last, value, fmt, precision);
}

}  // namespace zmij

#endif  // ZMIJ_TO_CHARS_H_
