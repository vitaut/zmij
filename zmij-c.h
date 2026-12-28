// A double-to-string conversion library: https://github.com/vitaut/zmij/
//
// Copyright (c) 2025 - present, Victor Zverovich
// Distributed under the MIT license (see LICENSE) or alternatively
// the Boost Software License, Version 1.0.

#ifndef ZMIJ_C_H_
#define ZMIJ_C_H_

#include <limits.h>   // INT_MAX
#include <stdbool.h>  // bool
#include <stddef.h>   // size_t
#include <stdint.h>   // uint64_t
#include <string.h>   // memcpy

#ifndef ZMIJ_API
#  define ZMIJ_API static inline
#endif

#ifdef ZMIJ_USE_INT128
// Use the provided definition.
#elif defined(__SIZEOF_INT128__)
#  define ZMIJ_USE_INT128 1
#else
#  define ZMIJ_USE_INT128 0
#endif

// Implementation details, use the zmij_write functions instead.
char* zmij_detail_write_f(float value, char* buffer);
char* zmij_detail_write(double value, char* buffer);
char* zmij_detail_write_scientific_f(float value, char* buffer, int num_digits);
char* zmij_detail_write_scientific(double value, char* buffer, int num_digits);
size_t zmij_detail_write_scientific_big(char* out, size_t n, double value,
                                        int precision);
char* zmij_detail_write_general_f(float value, char* buffer, int precision);
char* zmij_detail_write_general(double value, char* buffer, int precision);
size_t zmij_detail_write_general_big(char* out, size_t n, double value,
                                     int precision);
char* zmij_detail_write_fixed_f(float value, char* buffer, int precision);
char* zmij_detail_write_fixed(double value, char* buffer, int precision);
size_t zmij_detail_write_fixed_big(char* out, size_t n, double value,
                                   int precision);
char* zmij_detail_write_hex_f(float value, char* buffer);
char* zmij_detail_write_hex(double value, char* buffer);
char* zmij_detail_write_i32(int32_t value, char* buffer);
char* zmij_detail_write_u32(uint32_t value, char* buffer);
char* zmij_detail_write_i64(int64_t value, char* buffer);
char* zmij_detail_write_u64(uint64_t value, char* buffer);
#if ZMIJ_USE_INT128
char* zmij_detail_write_i128(__int128_t value, char* buffer);
char* zmij_detail_write_u128(__uint128_t value, char* buffer);
#endif

// A decimal floating-point number (negative ? -1 : 1) * sig * pow(10, exp).
// If exp is zmij_nonfinite_exp then the number is a NaN or an infinity and sig
// holds the raw binary significand.
typedef struct zmij_decimal {
  uint64_t sig;   // significand
  int exp;        // exponent
  bool negative;
} zmij_decimal;

enum { zmij_nonfinite_exp = INT_MAX };

/// Converts `value` into the shortest correctly rounded decimal representation.
/// Usage:
///   zmij_decimal dec = zmij_to_decimal(6.62607015e-34);
zmij_decimal zmij_to_decimal(double value);
zmij_decimal zmij_to_decimal_f(float value);

enum {
  // Minimum buffer sizes for zmij_write and zmij_write_f.
  zmij_float_buffer_size = 17,
  zmij_double_buffer_size = 34,
  // Buffer sizes that always suffice for the zmij_write_scientific functions
  // with precision up to 17 and the zmij_write_general ones with precision up
  // to 18; higher precision needs `precision + 8` bytes.
  zmij_float_scientific_buffer_size = 24,
  zmij_double_scientific_buffer_size = 25,
  // Buffer sizes that always suffice for the zmij_write_fixed functions with
  // precision up to 18.
  zmij_float_fixed_buffer_size = 59,
  zmij_double_fixed_buffer_size = 329,
  // Buffer sizes that always suffice for the zmij_write_hex functions.
  zmij_float_hex_buffer_size = 16,
  zmij_double_hex_buffer_size = 24,
  // Minimum buffer sizes for the integer zmij_write functions. They include
  // space for whole-block stores that may extend past the returned end pointer.
  zmij_uint32_buffer_size = 16,
  zmij_int32_buffer_size = 17,
  zmij_uint64_buffer_size = 20,
  zmij_int64_buffer_size = 21,
  zmij_uint128_buffer_size = 48,
  zmij_int128_buffer_size = 49,
};

/// Writes the shortest correctly rounded decimal representation of `value` to
/// `out` without a null terminator. Returns a pointer past the last character
/// written; if the representation exceeds `n` characters, only the first `n`
/// are written.
ZMIJ_API char* zmij_write(char* out, size_t n, double value) {
  if (n >= zmij_double_buffer_size) return zmij_detail_write(value, out);
  char buffer[zmij_double_buffer_size];
  size_t size = zmij_detail_write(value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_f(char* out, size_t n, float value) {
  if (n >= zmij_float_buffer_size) return zmij_detail_write_f(value, out);
  char buffer[zmij_float_buffer_size];
  size_t size = zmij_detail_write_f(value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

/// Writes `value` in scientific format with `precision` digits after the
/// decimal point (e.g. 1.234e+05) to `out`, without a null terminator, like
/// printf's %e. A negative `precision` defaults to 6.
///
/// Returns a pointer past the last character written; if the representation
/// exceeds `n` characters, only the first `n` are written.
ZMIJ_API char* zmij_write_scientific(char* out, size_t n, double value,
                                          int precision) {
  if (precision < 0) precision = 6;
  if (precision >= 18) {
    size_t size = zmij_detail_write_scientific_big(out, n, value, precision);
    return out + (size < n ? size : n);
  }
  if (n >= zmij_double_scientific_buffer_size)
    return zmij_detail_write_scientific(value, out, precision + 1);
  char buffer[zmij_double_scientific_buffer_size];
  size_t size =
      zmij_detail_write_scientific(value, buffer, precision + 1) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_scientific_f(char* out, size_t n, float value,
                                            int precision) {
  if (precision < 0) precision = 6;
  if (precision >= 18) {
    // A float is exact as a double, so both produce the same digits.
    size_t size =
        zmij_detail_write_scientific_big(out, n, (double)value, precision);
    return out + (size < n ? size : n);
  }
  if (n >= zmij_float_scientific_buffer_size)
    return zmij_detail_write_scientific_f(value, out, precision + 1);
  char buffer[zmij_float_scientific_buffer_size];
  size_t size =
      zmij_detail_write_scientific_f(value, buffer, precision + 1) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

/// Writes `value` in general format with up to `precision` significant digits
/// and no trailing zeros (e.g. 1.5 or 1.5e+20) to `out`, without a null
/// terminator. Fixed notation is used when `value`'s decimal exponent is in
/// [-4, precision), and scientific otherwise. A negative `precision` defaults
/// to 6 and zero is treated as 1, matching printf.
///
/// Returns a pointer past the last character written; if the representation
/// exceeds `n` characters, only the first `n` are written.
ZMIJ_API char* zmij_write_general(char* out, size_t n, double value,
                                       int precision) {
  if (precision <= 1) precision = precision < 0 ? 6 : 1;
  if (precision > 18) {
    size_t size = zmij_detail_write_general_big(out, n, value, precision);
    return out + (size < n ? size : n);
  }
  if (n >= zmij_double_scientific_buffer_size)
    return zmij_detail_write_general(value, out, precision);
  char buffer[zmij_double_scientific_buffer_size];
  size_t size = zmij_detail_write_general(value, buffer, precision) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_general_f(char* out, size_t n, float value,
                                         int precision) {
  if (precision <= 1) precision = precision < 0 ? 6 : 1;
  if (precision > 18) {
    // A float is exact as a double, so both produce the same digits.
    size_t size =
        zmij_detail_write_general_big(out, n, (double)value, precision);
    return out + (size < n ? size : n);
  }
  if (n >= zmij_float_scientific_buffer_size)
    return zmij_detail_write_general_f(value, out, precision);
  char buffer[zmij_float_scientific_buffer_size];
  size_t size = zmij_detail_write_general_f(value, buffer, precision) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

/// Writes `value` in fixed notation with exactly `precision` digits after the
/// decimal point (e.g. 1.500) to `out`, without a null terminator. The result
/// is the exact value correctly rounded (ties to even), matching printf's %f.
/// A negative `precision` defaults to 6.
///
/// Returns a pointer past the last character written; if the representation
/// exceeds `n` characters, only the first `n` are written.
ZMIJ_API char* zmij_write_fixed(char* out, size_t n, double value,
                                     int precision) {
  if (precision < 0) precision = 6;
  if (precision > 18) {
    size_t size = zmij_detail_write_fixed_big(out, n, value, precision);
    return out + (size < n ? size : n);
  }
  if (n >= zmij_double_fixed_buffer_size)
    return zmij_detail_write_fixed(value, out, precision);
  char buffer[zmij_double_fixed_buffer_size];
  size_t size = zmij_detail_write_fixed(value, buffer, precision) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_fixed_f(char* out, size_t n, float value,
                                       int precision) {
  if (precision < 0) precision = 6;
  if (precision > 18) {
    // A float is exact as a double, so both produce the same digits.
    size_t size = zmij_detail_write_fixed_big(out, n, (double)value, precision);
    return out + (size < n ? size : n);
  }
  if (n >= zmij_float_fixed_buffer_size)
    return zmij_detail_write_fixed_f(value, out, precision);
  char buffer[zmij_float_fixed_buffer_size];
  size_t size = zmij_detail_write_fixed_f(value, buffer, precision) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

/// Writes `value` in hexadecimal floating-point notation (like printf's %a) in
/// its shortest form (e.g. -0x1.8p+1) to `out`, without a null terminator.
/// Subnormals have a leading 0 and the minimum exponent, like glibc's printf
/// and std::to_chars (e.g. 0x0.0000000000001p-1022).
///
/// Returns a pointer past the last character written; if the representation
/// exceeds `n` characters, only the first `n` are written.
ZMIJ_API char* zmij_write_hex(char* out, size_t n, double value) {
  if (n >= zmij_double_hex_buffer_size)
    return zmij_detail_write_hex(value, out);
  char buffer[zmij_double_hex_buffer_size];
  size_t size = zmij_detail_write_hex(value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_hex_f(char* out, size_t n, float value) {
  if (n >= zmij_float_hex_buffer_size)
    return zmij_detail_write_hex_f(value, out);
  char buffer[zmij_float_hex_buffer_size];
  size_t size = zmij_detail_write_hex_f(value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

/// Writes the decimal representation of `value` to `out` without a null
/// terminator. Returns a pointer past the last character written; if the
/// representation exceeds `n` characters, only the first `n` are written.
ZMIJ_API char* zmij_write_int(char* out, size_t n, int value) {
  if (n >= zmij_int32_buffer_size)
    return zmij_detail_write_i32((int32_t)value, out);
  char buffer[zmij_int32_buffer_size];
  size_t size = zmij_detail_write_i32((int32_t)value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_uint(char* out, size_t n, unsigned value) {
  if (n >= zmij_uint32_buffer_size)
    return zmij_detail_write_u32((uint32_t)value, out);
  char buffer[zmij_uint32_buffer_size];
  size_t size = zmij_detail_write_u32((uint32_t)value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_llong(char* out, size_t n, long long value) {
  if (n >= zmij_int64_buffer_size)
    return zmij_detail_write_i64((int64_t)value, out);
  char buffer[zmij_int64_buffer_size];
  size_t size = zmij_detail_write_i64((int64_t)value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_ullong(char* out, size_t n,
                                 unsigned long long value) {
  if (n >= zmij_uint64_buffer_size)
    return zmij_detail_write_u64((uint64_t)value, out);
  char buffer[zmij_uint64_buffer_size];
  size_t size = zmij_detail_write_u64((uint64_t)value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_long(char* out, size_t n, long value) {
  if (sizeof(long) <= sizeof(int32_t))
    return zmij_write_int(out, n, (int)value);
  return zmij_write_llong(out, n, value);
}

ZMIJ_API char* zmij_write_ulong(char* out, size_t n, unsigned long value) {
  if (sizeof(unsigned long) <= sizeof(uint32_t))
    return zmij_write_uint(out, n, (unsigned)value);
  return zmij_write_ullong(out, n, value);
}

#if ZMIJ_USE_INT128
ZMIJ_API char* zmij_write_int128(char* out, size_t n, __int128_t value) {
  if (n >= zmij_int128_buffer_size) return zmij_detail_write_i128(value, out);
  char buffer[zmij_int128_buffer_size];
  size_t size = zmij_detail_write_i128(value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}

ZMIJ_API char* zmij_write_uint128(char* out, size_t n, __uint128_t value) {
  if (n >= zmij_uint128_buffer_size) return zmij_detail_write_u128(value, out);
  char buffer[zmij_uint128_buffer_size];
  size_t size = zmij_detail_write_u128(value, buffer) - buffer;
  if (size > n) size = n;
  memcpy(out, buffer, size);
  return out + size;
}
#endif  // ZMIJ_USE_INT128

#endif  // ZMIJ_C_H_
