// A double-to-string conversion library: https://github.com/vitaut/zmij/
//
// Copyright (c) 2025 - present, Victor Zverovich
// Distributed under the MIT license (see LICENSE) or alternatively
// the Boost Software License, Version 1.0.

#include "zmij.h"

#include <assert.h>  // assert
#include <float.h>   // DBL_MANT_DIG, LDBL_MANT_DIG
#include <stddef.h>  // size_t
#include <stdint.h>  // uint64_t
#include <string.h>  // memcpy

#include <limits>       // std::numeric_limits
#include <type_traits>  // std::conditional

#if ZMIJ_USE_NEON
#  include <arm_neon.h>
#endif
#if ZMIJ_USE_SSE4_1
#  include <smmintrin.h>
#elif ZMIJ_USE_SSE
#  include <emmintrin.h>
#endif

#ifdef __aarch64__
#  define ZMIJ_AARCH64 1
#else
#  define ZMIJ_AARCH64 0
#endif

#ifdef __clang__
#  define ZMIJ_CLANG_VERSION (__clang_major__ * 100 + __clang_minor__)
#else
#  define ZMIJ_CLANG_VERSION 0
#endif

#ifndef ZMIJ_USE_EXP_STRING_TABLE
#  define ZMIJ_USE_EXP_STRING_TABLE ZMIJ_OPTIMIZE_SIZE == 0
#endif

// Declares struct members that must live in memory on ARM64 but are encoded as
// immediates in the x64 assembly.
#ifdef ZMIJ_CONST_DECL
// Use the provided definition.
#elif ZMIJ_AARCH64
#  define ZMIJ_CONST_DECL
#else
#  define ZMIJ_CONST_DECL static constexpr
#endif

#if ZMIJ_USE_CONSTEXPR
#  define ZMIJ_DEFAULT(...) = __VA_ARGS__
#else
// A default member initializer makes its class a non-aggregate in C++11.
#  define ZMIJ_DEFAULT(...)
#endif

namespace {

[[ZMIJ_MAYBE_UNUSED]] inline auto ctz(uint64_t x) noexcept -> int {
  assert(x != 0);
#if ZMIJ_HAS_BUILTIN(__builtin_ctzll) || ZMIJ_GNUC_BUILTINS
  return __builtin_ctzll(x);
#elif defined(_M_AMD64) || defined(_M_ARM64)
  unsigned long idx;
  _BitScanForward64(&idx, x);
  return idx;
#elif ZMIJ_MSC_VERSION
  unsigned long idx;
  if (_BitScanForward(&idx, uint32_t(x))) return idx;
  _BitScanForward(&idx, uint32_t(x >> 32));
  return idx + 32;
#else
  int n = 0;
  for (; (x & 1) == 0; x >>= 1) ++n;
  return n;
#endif
}

// Returns true_value if condition != 0, else false_value, without branching.
ZMIJ_INLINE auto select(uint64_t condition, int64_t true_value,
                        int64_t false_value) -> int64_t {
  // Clang can figure it out on its own.
  if (!ZMIJ_X86_64 || ZMIJ_CLANG_VERSION)
    return condition ? true_value : false_value;
  ZMIJ_ASM(
      volatile("test %2, %2\n\t"
               "cmovne %1, %0\n\t" :  //
               "+r"(false_value) : "r"(true_value),
               "r"(condition) : "cc"));
  return false_value;
}

using zmij::detail::bigint;
using zmij::detail::byteswap;
using zmij::detail::clz;
using zmij::detail::compute_dec_exp;
using zmij::detail::compute_exp_shift;
using zmij::detail::float_traits;
using zmij::detail::is_big_endian;
using zmij::detail::uint128;
using zmij::detail::uint128_t;
using zmij::detail::umul128;
using zmij::detail::umul192_hi128;
using zmij::detail::write2;
using zmij::detail::write_digits;

#if ZMIJ_USE_INT128 && defined(__APPLE__)
constexpr bool use_umul128_hi64 = true;  // Use umul128_hi64 for division.
#else
constexpr bool use_umul128_hi64 = false;
#endif

ZMIJ_CONSTEXPR auto umul128_hi64(uint64_t x, uint64_t y) noexcept -> uint64_t {
  return uint64_t(umul128(x, y) >> 64);
}

// Returns (x * y + c) >> 64.
inline auto umul128_add_hi64(uint64_t x, uint64_t y, uint64_t c) noexcept
    -> uint64_t {
#if ZMIJ_USE_INT128
  return uint64_t((uint128_t(x) * y + c) >> 64);
#else
  auto p = umul128(x, y);
  return p.hi + (p.lo + c < p.lo);
#endif
}

// Computes a power of ten on the fly (no tables): 10**k = 5**k * 2**k. We raise
// 5 (or 1/5 for k < 0) to the k as a fixed-width significand * 2**exp, top bit
// set in work_limbs little-endian limbs, folding 2**k into the exponent.
namespace pow10 {
constexpr int work_bits = 320;                  // internal working precision
constexpr int work_limbs = work_bits / 64;      // working limbs (5)
constexpr int result_bits = 256;                // bits kept in a returned power
constexpr int result_limbs = result_bits / 64;  // result limbs (4)
constexpr int max_exp = 6000;

// out[0..na+nb) = a[0..na) * b[0..nb), base 2**64, little endian.
void mul(const uint64_t* a, int na, const uint64_t* b, int nb,
         uint64_t* out) noexcept {
  memset(out, 0, size_t(na + nb) * sizeof(*out));
  for (int i = 0; i < na; ++i) {
    uint64_t carry = 0;
    for (int j = 0; j < nb; ++j) {
      uint128_t p = umul128(a[i], b[j]);
      uint64_t lo = uint64_t(p), hi = uint64_t(p >> 64);
      uint64_t s = out[i + j] + lo;
      uint64_t c = uint64_t(s < lo);
      s += carry;
      c += uint64_t(s < carry);
      out[i + j] = s;
      carry = hi + c;
    }
    out[i + nb] = carry;  // this limb is still zero: prior rows stop at i+nb-1
  }
}

// out[0..outn) = bits [shift, shift + 64*outn) of a[0..n), truncating low bits.
void extract(const uint64_t* a, int n, int shift, uint64_t* out,
             int outn) noexcept {
  int ws = shift >> 6, bs = shift & 63;
  for (int i = 0; i < outn; ++i) {
    uint64_t lo = ws + i < n ? a[ws + i] : 0;
    uint64_t hi = ws + i + 1 < n ? a[ws + i + 1] : 0;
    out[i] = bs != 0 ? (lo >> bs | hi << (64 - bs)) : lo;
  }
}

// r = a * b kept to work_bits (floor); returns the extra binary exponent shift.
auto fmul(const uint64_t* a, const uint64_t* b, uint64_t* r) noexcept -> int {
  uint64_t prod[2 * work_limbs];
  mul(a, work_limbs, b, work_limbs, prod);
  // Both operands are normalized, so the product's MSB is bit 638 or 639.
  int shift = work_bits - 1 + int(prod[2 * work_limbs - 1] >> 63);
  extract(prod, 2 * work_limbs, shift, r, work_limbs);
  return shift;
}

// Computes base**n (n >= 0) to work_bits, truncating after each multiply, and
// returns rexp with r * 2**rexp <= base**n (a lower approximation). Squares
// base in place, so it is clobbered on return.
auto fpow(uint64_t* base, int base_exp, int n, uint64_t* r) noexcept -> int {
  memset(r, 0, work_limbs * sizeof(*r));
  r[work_limbs - 1] = uint64_t(1) << 63;  // 1.0
  int rexp = 1 - work_bits;
  while (n != 0) {
    if ((n & 1) != 0) rexp += base_exp + fmul(r, base, r);
    n >>= 1;
    if (n != 0) base_exp = 2 * base_exp + fmul(base, base, base);
  }
  return rexp;
}

// Returns e such that m[0..result_limbs) = floor(10**x / 2**e), with m
// normalized to result_bits (top bit set). Requires |x| <= max_exp.
[[ZMIJ_MAYBE_UNUSED]] auto compute(int x, uint64_t* m) noexcept -> int {
  assert(x >= -max_exp && x <= max_exp);
  (void)max_exp;
  uint64_t p[work_limbs];
  int pe;
  if (x >= 0) {
    uint64_t five[work_limbs] = {};
    five[work_limbs - 1] = uint64_t(5) << 61;  // value 5, top bit set
    pe = fpow(five, 3 - work_bits, x, p);
  } else {
    uint64_t inv5[work_limbs];
    for (auto& limb : inv5) limb = 0xccccccccccccccccu;  // floor(2**322 / 5)
    pe = fpow(inv5, -work_bits - 2, -x, p);  // 1/5, exponent -(work_bits + 2)
  }
  // Truncate p to result_bits; guard bits absorb fpow rounding to exact floor.
  for (int k = 0; k < result_limbs; ++k)
    m[k] = p[k + (work_limbs - result_limbs)];
  return pe + (work_limbs - result_limbs) * 64 + x;  // 10**x = 5**x * 2**x
}
}  // namespace pow10

// Returns the 128-bit `value` shifted right by `n` bits (n >= 1), rounded to
// nearest with ties to even.
auto shr_round_even(uint128_t value, int n) noexcept -> uint128_t {
  if (n >= 128) {  // everything shifts out; 2**127 is the only in-range tie
    uint128_t half = uint128_t(1) << 127;
    return n == 128 && half < value ? uint128_t(1) : uint128_t(0);
  }
  uint128_t q = value >> n;
  uint128_t rem = (value << (128 - n)) >> (128 - n);  // discarded low n bits
  uint128_t half = uint128_t(1) << (n - 1);
  if (half < rem || ((uint64_t(q) & 1) && !(rem < half))) ++q;
  return q;
}

// Type of a decimal exponent used as a table index. A 64-bit type avoids sign
// extension on x86-64 while AArch64 can fold it into addressing.
using dec_exp_type = std::conditional<ZMIJ_X86_64, int64_t, int>::type;

constexpr uint64_t pow10s[] = {
    1,
    10,
    100,
    1000,
    10000,
    100000,
    1000000,
    10000000,
    100000000,
    1000000000,
    10000000000,
    100000000000,
    1000000000000,
    10000000000000,
    100000000000000,
    1000000000000000,
    10000000000000000,
    100000000000000000,
    1000000000000000000,
};

// 128-bit significands of powers of 10 rounded down.
struct pow10_significand_table {
  static constexpr bool compress =
      ZMIJ_OPTIMIZE_SIZE != 0 || ZMIJ_USE_CONSTEXPR == 0;
  static constexpr bool split_tables = !compress && ZMIJ_AARCH64 != 0;
  static constexpr int num_pow10s = 649;
  uint64_t data[compress ? 1 : num_pow10s * 2] = {};

  static ZMIJ_CONSTEXPR auto make() -> pow10_significand_table {
    pow10_significand_table t;
    for (int i = 0; i < num_pow10s && !compress; ++i) {
      uint128 result = zmij::detail::compute_pow10(i - 307);
      if (split_tables) {
        t.data[num_pow10s - i - 1] = result.hi;
        t.data[num_pow10s * 2 - i - 1] = result.lo;
      } else {
        t.data[(num_pow10s - i - 1) * 2] = result.hi;
        t.data[(num_pow10s - i - 1) * 2 + 1] = result.lo;
      }
    }
    return t;
  }

  ZMIJ_CONSTEXPR20 auto operator[](dec_exp_type dec_exp) const noexcept
      -> uint128 {
    constexpr int dec_exp_min = -307;
    if (compress) return zmij::detail::compute_pow10(int(dec_exp));
    // The caller passes -e - 1 as dec_exp, so ~dec_exp recovers e.
    if (!split_tables) {
      const uint64_t* p = data + (num_pow10s + dec_exp_min) * 2;
      p += ~dec_exp * 2;
      return {p[0], p[1]};
    }
    // Picking the base so that e itself is the index lets both loads share sxtw
    // addressing.
    const uint64_t* p = data + num_pow10s + dec_exp_min;
    if (!zmij::detail::is_constant_evaluated()) ZMIJ_ASM(("" : "+r"(p)));
    return {p[~dec_exp], p[~dec_exp + num_pow10s]};
  }
};

// Shifts by exponent, stored as 1 - compute_exp_shift(...) in [1, 4] so that
// the same right shift applies to both bin_sig << (extra_shift + 1), giving
// the scaled significand, and pow10.hi, giving half ulp.
struct exp_shift_table {
  static constexpr bool enable = ZMIJ_OPTIMIZE_SIZE == 0 && ZMIJ_USE_CONSTEXPR;
  // extra_shift in [4, 10]: >= 4 keeps the top four bits of the fraction in
  // p.hi for the digit lookup (and the shift exact), <= 10 keeps
  // bin_sig << (extra_shift + 1) in 64 bits (bin_sig < 2**53).
  static constexpr int extra_shift = 9;
  unsigned char data[enable ? float_traits<double>::exp_mask + 1 : 1] = {};

  static ZMIJ_CONSTEXPR auto make() -> exp_shift_table {
    exp_shift_table t;
    for (int raw_exp = 0; raw_exp < int(sizeof(t.data)) && enable; ++raw_exp) {
      int bin_exp = raw_exp - float_traits<double>::exp_offset;
      if (raw_exp == 0) ++bin_exp;
      int dec_exp = compute_dec_exp(bin_exp);
      t.data[raw_exp] = uint8_t(1 - compute_exp_shift(bin_exp, dec_exp + 1));
    }
    return t;
  }
};

// The high half of 10**(-dec_exp - 1) by raw float exponent, so that the
// float path's load doesn't wait for dec_exp.
struct float_pow10_table {
  static constexpr bool enable = exp_shift_table::enable;
  uint64_t data[enable ? float_traits<float>::exp_mask + 1 : 1] = {};

  static ZMIJ_CONSTEXPR auto make() -> float_pow10_table {
    float_pow10_table t;
    for (int raw_exp = 0;
         raw_exp < int(sizeof(t.data) / sizeof(t.data[0])) && enable;
         ++raw_exp) {
      int bin_exp = raw_exp - float_traits<float>::exp_offset;
      if (raw_exp == 0) ++bin_exp;
      t.data[raw_exp] =
          zmij::detail::compute_pow10(-compute_dec_exp(bin_exp) - 1).hi;
    }
    return t;
  }
};

// An optional table of precomputed exponent strings for exponential notation.
// Each entry packs "e+dd" or "e+ddd" into a uint64_t with the length in byte 7.
struct exp_string_table {
  static constexpr bool enable =
      ZMIJ_USE_EXP_STRING_TABLE && ZMIJ_USE_CONSTEXPR;
  using traits = float_traits<double>;
  static constexpr int min_dec_exp =
      traits::min_exponent10 - traits::max_digits10;
  static constexpr int offset = -min_dec_exp;
  uint64_t data[enable ? traits::max_exponent10 - min_dec_exp + 1 : 1] = {};

  static ZMIJ_CONSTEXPR auto make() -> exp_string_table {
    exp_string_table t;
    for (int e = min_dec_exp; e <= traits::max_exponent10 && enable; ++e) {
      uint64_t abs_e = uint64_t(e >= 0 ? e : -e);
      // Left-aligning a two-digit exponent pads it with the '0' byte 4 holds.
      uint64_t ddd = abs_e < 100 ? abs_e * 10 : abs_e;
      uint64_t val = (ddd / 100 + '0') | ((ddd / 10 % 10 + '0') << 8) |
                     ((ddd % 10 + '0') << 16);
      uint64_t len = 4 + (abs_e >= 100);
      // Bytes: 'e', sign, two digits, a third digit or '0', '.', '0', length.
      // The float emitters insert an entry whole and add their last digit to
      // the '0' in byte 4, so the point and the zero their shuffles need ride
      // along and the length lands in a register byte nothing reads; the
      // double path stores all eight bytes and returns past `len` of them.
      t.data[e + offset] = (len << 56) | (uint64_t('0') << 48) |
                           (uint64_t('.') << 40) | (val << 16) |
                           (uint64_t(e >= 0 ? '+' : '-') << 8) | 'e';
    }
    return t;
  }
};

// Shuffle vectors to build float strings in both fixed and exponential
// notation.
//
// Byte positions in the source register assembled by write_float_simd:
//   bytes [0, exp_pos):              BCD ASCII digits (reversed)
//   bytes [exp_pos, exp_pos + 4):    exponent string "e±NN"
//   byte  last_digit_pos:            rounded last digit
//   byte  point_pos:                 '.'
//   byte  zero_pos:                  '0', repeated by the shuffle for fixed
//                                    notation's leading zeros and its
//                                    integer-part padding
//
// The shuffle length (max 14) is stored in byte 15; the corresponding output
// byte is past the string and ignored by the caller.
//
// Entries cover both output shapes so that choosing between them is a clamped
// index rather than a branch: slots [0, sci_slot) hold the fixed layout for
// each dec_exp in [min_fixed_dec_exp, max_fixed_dec_exp], and sci_slot holds
// the exponential layout. Keep it branchless: floats reach the fixed range
// often enough that predicting the shape costs more than emitting it.
//
// Within a row, the number of trailing zero bytes selects the shuffle.
// A rounded last digit uses the full padded BCD, so its row repeats one entry.
struct float_shuffle_table {
  static constexpr bool enable = ZMIJ_OPTIMIZE_SIZE == 0 &&
                                 (ZMIJ_USE_SSE4_1 || ZMIJ_USE_NEON) &&
                                 exp_string_table::enable;
  using traits = float_traits<float>;
  static constexpr unsigned char exp_pos = 8;
  static constexpr unsigned char last_digit_pos = 12;
  static constexpr unsigned char point_pos = 13;
  static constexpr unsigned char zero_pos = 14;
  static constexpr int num_bcd_digits = 8;
  static constexpr int num_variants = num_bcd_digits * 4;  // 4 rows per slot
  static constexpr int sci_slot =
      traits::max_fixed_dec_exp - traits::min_fixed_dec_exp + 1;
  static constexpr int num_slots = sci_slot + 1;
  static constexpr int num_shuffles = num_slots * num_variants;
  alignas(16) unsigned char data[enable ? num_shuffles * 16 : 1] = {};

  struct entry {
    const unsigned char* shuffle;
    unsigned char length;
  };

  // A `dec_exp` outside the fixed range clamps onto the scientific slot.
  ZMIJ_CONSTEXPR auto get_row(int dec_exp, bool has_last_digit,
                              bool has_extra_digit) const noexcept
      -> const unsigned char* {
    unsigned rel = unsigned(dec_exp - traits::min_fixed_dec_exp);
    unsigned slot = rel < unsigned(sci_slot) ? rel : unsigned(sci_slot);
    unsigned row = (slot * 2 + has_last_digit) * 2 + has_extra_digit;
    return data + size_t(row) * (num_bcd_digits * 16);
  }

  // `bcd_ctz` is ctz of the nonzero unshuffled BCD.
  static ZMIJ_CONSTEXPR auto get_entry(const unsigned char* row,
                                       unsigned bcd_ctz) noexcept -> entry {
    const unsigned char* e = row + size_t(bcd_ctz & ~7u) * 2;
    return entry{e, e[15]};
  }

  // Source-register positions of the significand digits, msb first.
  struct sig_shuffle {
    unsigned char pos[traits::max_digits10];
    int len;
  };

  static ZMIJ_CONSTEXPR auto make_sig_shuffle(int num_digits,
                                              bool has_last_digit,
                                              bool has_extra_digit) noexcept
      -> sig_shuffle {
    sig_shuffle s = sig_shuffle();
    int leading_pos = has_extra_digit ? 7 : 6;
    // Always the full padded BCD in the significand plus a last-digit char;
    // for !has_extra_digit its leading '0' is shown.
    s.len =
        (has_last_digit ? num_bcd_digits : num_digits - 1) + has_extra_digit;
    if (s.len < 1) s.len = 1;
    for (int j = 0; j < s.len - has_last_digit; ++j)
      s.pos[j] = uint8_t(leading_pos - j);
    if (has_last_digit) s.pos[s.len - 1] = last_digit_pos;
    return s;
  }

  static ZMIJ_CONSTEXPR auto make() -> float_shuffle_table {
    float_shuffle_table t;
    for (int idx = 0; idx < num_variants && enable; ++idx) {
      int row = idx / num_bcd_digits;
      sig_shuffle s = make_sig_shuffle(num_bcd_digits - idx % num_bcd_digits,
                                       (row & 2) != 0, (row & 1) != 0);
      for (int slot = 0; slot < num_slots; ++slot) {
        unsigned char* out = &t.data[(slot * num_variants + idx) * 16];
        // Shuffle high bit: output 0.
        for (int i = 0; i < 16; ++i) out[i] = 0x80;
        int dec_exp = slot + traits::min_fixed_dec_exp;
        int len = 0;

        // Every shape is an integer part, '.', a fraction, and for the
        // exponential slot a trailing exponent. Only the split point differs;
        // when it falls left of the digits there is no integer digit, just a
        // '0', and the shortfall becomes leading zeros in the fraction.
        int int_digits = slot == sci_slot ? 1 : dec_exp + 1;
        int split = int_digits > 0 ? int_digits : 0;
        int lead_zeros = split - int_digits;
        int int_sig = split < s.len ? split : s.len;  // integer digits present
        if (int_digits < 1) out[len++] = zero_pos;
        for (int j = 0; j < int_sig; ++j) out[len++] = s.pos[j];
        for (int z = int_sig; z < split; ++z) out[len++] = zero_pos;
        // A significand that ends at or before the split leaves no fraction,
        // so the point is dropped: "5e+02", not "5.0e+02".
        if (split < s.len) {
          out[len++] = point_pos;
          for (int z = 0; z < lead_zeros; ++z) out[len++] = zero_pos;
          for (int j = split; j < s.len; ++j) out[len++] = s.pos[j];
        }
        if (slot == sci_slot) {
          for (int i = 0; i < 4; ++i) out[len++] = uint8_t(exp_pos + i);
        }
        out[15] = uint8_t(len);
      }
    }
    return t;
  }
};

constexpr auto fixed_entry_align() noexcept -> int {
  // 64 aligns entry to a cache line; 32 makes indexing use `lsl #5` rather
  // than `umaddl`.
  return ZMIJ_USE_SSE4_1 ? 64 : ZMIJ_AARCH64 && !ZMIJ_OPTIMIZE_SIZE ? 32 : 1;
}

// Per-decimal-exponent buffer layout for branchless fixed-notation output.
// Each entry holds the byte positions of the leading zeros, decimal point,
// and end of output, indexed by the decimal exponent (dec_exp).
struct fixed_layout_table {
  static constexpr bool enable = ZMIJ_USE_CONSTEXPR != 0;
  using traits = float_traits<double>;
  static constexpr int num_fixed =
      traits::max_fixed_dec_exp - traits::min_fixed_dec_exp + 1;

  struct alignas(fixed_entry_align()) entry {
#if ZMIJ_USE_SSE4_1
    // pshufb table mapping BCD bytes to their output slots; the decimal-point
    // slot (if any) holds a zero-marker (high bit set). Indexed by extra_digit.
    // Read via aligned load (_mm_load_si128), so must be 16-byte aligned.
    alignas(16) unsigned char shuffle[2][16];
#endif
    // Byte offset past leading "0.00..." before first significant digit.
    unsigned char start_pos;
    unsigned char point_pos;
    // Start position for shifting digits right by one to insert the point.
    unsigned char shift_pos;
#if ZMIJ_USE_SSE4_1
    // Buffer-relative position of the last_digit byte, indexed by
    // has_extra_digit. Only used for bcd_size == 16 (doubles).
    unsigned char last_digit_pos[2];
#endif
    // Offset past the end of fixed-notation output, indexed by sig length - 1.
    unsigned char end_pos[traits::max_digits10];
  };
  entry data[enable ? num_fixed : 1] = {};

  static ZMIJ_CONSTEXPR auto compute(int dec_exp) noexcept -> entry {
    entry e = entry();

    e.start_pos = uint8_t(dec_exp < -0 ? 1 - dec_exp : 0);
    e.point_pos = uint8_t(dec_exp >= 0 ? 1 + dec_exp : 1);
    e.shift_pos = uint8_t(e.point_pos + (dec_exp >= 0));

#if ZMIJ_USE_SSE4_1
    constexpr int bcd_size = 16;
    for (int extra = 0; extra < 2; ++extra) {
      int len = bcd_size + extra - 1;
      e.last_digit_pos[extra] = uint8_t(len + (0 <= dec_exp && dec_exp < len));
    }

    // BCD digit k is at byte 15 - k; digit 0 is a leading zero unless there
    // is an extra digit. 128 matches no slot if the point isn't in the digits.
    int point_slot = (dec_exp >= 0 && dec_exp <= 14) ? 1 + dec_exp : 128;
    for (int extra = 0; extra < 2; ++extra) {
      int bcd_idx = bcd_size - 1 - !extra;
      for (int i = 0; i < bcd_size; ++i)
        e.shuffle[extra][i] = uint8_t(i == point_slot ? 0xFF : bcd_idx--);
    }
#endif  // ZMIJ_USE_SSE4_1

    for (int n = 1; n <= traits::max_digits10; ++n) {
      int end_pos = n;
      if (dec_exp >= 0) end_pos = n > dec_exp + 1 ? n + 1 : dec_exp + 1;
      e.end_pos[n - 1] = uint8_t(end_pos);
    }
    return e;
  }

  static ZMIJ_CONSTEXPR auto make() -> fixed_layout_table {
    fixed_layout_table t;
    for (int dec_exp = traits::min_fixed_dec_exp;
         dec_exp <= traits::max_fixed_dec_exp && enable; ++dec_exp)
      t.data[dec_exp - traits::min_fixed_dec_exp] = compute(dec_exp);
    return t;
  }

  ZMIJ_CONSTEXPR auto get(int dec_exp, entry& scratch) const noexcept
      -> const entry& {
    constexpr auto min = traits::min_fixed_dec_exp;
    assert(dec_exp >= min && dec_exp <= traits::max_fixed_dec_exp);
    if (!enable) return scratch = compute(dec_exp);
    return data[unsigned(dec_exp - min)];
  }
};

inline auto count_trailing_nonzeros(uint64_t x) noexcept -> int {
  // We count the number of bytes until there are only zeros left.
  // The code is equivalent to
  //   return 8 - clz(x) / 8
  // but if the BSR instruction is emitted (as gcc on x64 does with
  // default settings), subtracting the constant before dividing allows
  // the compiler to combine it with the subtraction which it inserts
  // due to BSR counting in the opposite direction.
  //
  // Additionally, the BSR instruction requires a zero check.  Since the
  // high bit is unused we can avoid the zero check by shifting the
  // datum left by one and inserting a sentinel bit at the end. This can
  // be faster than the automatically inserted range check.
  if (is_big_endian) x = byteswap(x);
  // Use size_t for native arithmetic.
  return int((size_t(70) - size_t(clz((x << 1) | 1))) / 8);
}

// Converts value in the range [0, 100) to a string. GCC generates a bit better
// code when value is pointer-size (https://www.godbolt.org/z/5fEPMT1cc).
inline auto digits2(size_t value) noexcept -> const char* {
  // Align data since unaligned access may be slower when crossing a
  // hardware-specific boundary.
  alignas(2) static const char data[] =
      "0001020304050607080910111213141516171819"
      "2021222324252627282930313233343536373839"
      "4041424344454647484950515253545556575859"
      "6061626364656667686970717273747576777879"
      "8081828384858687888990919293949596979899";
  return &data[value * 2];
}

constexpr int div10k_exp = 40;
constexpr uint32_t div10k_sig = uint32_t((1ull << div10k_exp) / 10000 + 1);
constexpr uint32_t neg10k_u32 = uint32_t((1ull << 32) - 10000);

constexpr int div100_exp = 19;
constexpr uint32_t div100_sig = (1 << div100_exp) / 100 + 1;
constexpr uint32_t neg100_u32 = (1 << 16) - 100;

constexpr int div10_exp = 10;
constexpr uint32_t div10_sig = (1 << div10_exp) / 10 + 1;
constexpr uint32_t neg10_u32 = (1 << 8) - 10;

constexpr uint64_t zeros = 0x0101010101010101u * '0';

struct data {
  static constexpr auto splat64(uint64_t x) -> uint128 { return {x, x}; }
  static constexpr auto splat32(uint32_t x) -> uint128 {
    return splat64(uint64_t(x) << 32 | x);
  }
  static constexpr auto splat16(uint16_t x) -> uint128 {
    return splat32(uint32_t(x) << 16 | x);
  }
  static constexpr auto pack8(uint8_t a, uint8_t b, uint8_t c, uint8_t d,  //
                              uint8_t e, uint8_t f, uint8_t g, uint8_t h)
      -> uint64_t {
    using u64 = uint64_t;
    return u64(h) << 56 | u64(g) << 48 | u64(f) << 40 | u64(e) << 32 |
           u64(d) << 24 | u64(c) << 16 | u64(b) << +8 | u64(a);
  }

  // Keep first: arm64 folds a register index into ldrb only at offset zero.
  exp_shift_table exp_shifts =
      exp_shift_table::enable ? exp_shift_table::make() : exp_shift_table();

  // Compute the rounded extra digit as (fractional + digit_offsets[i]) >> 60
  // for the top 4 bits i = fractional >> 60. Fractions with the same i span at
  // most one rounding boundary t, below which the digit is b, and the entry
  // ((b + 1) << 60) - t makes the sum carry into the top 4 bits from t on
  // (t = i << 60 if none). Equivalent to (fractional * 10 + 2**63 + 6) >> 64
  // with 2.5 rounded to even, as proved by table_digit_eq in Zmij.lean.
  uint64_t digit_offsets[16] = {
      0x0333333333333333, 0, 0xf99999999999999a, 0xf000000000000000,
      0xefffffffffffffff, 0xe666666666666667, 0xe000000000000000,
      0xdccccccccccccccd, 0xd333333333333333, 0xd000000000000000,
      0xc99999999999999a, 0xc000000000000000, 0xc000000000000000,
      0xb666666666666667, 0xb000000000000000, 0xaccccccccccccccd};
  // Upper 32 bits of digit_offsets, except entry 2, which is one more to
  // compensate for truncating the fraction to 32 bits. float-check verifies
  // the table on all floats.
  uint32_t float_digit_offsets[16] = {
      0x03333333, 0x00000000, 0xf999999a, 0xf0000000, 0xefffffff, 0xe6666666,
      0xe0000000, 0xdccccccc, 0xd3333333, 0xd0000000, 0xc9999999, 0xc0000000,
      0xc0000000, 0xb6666666, 0xb0000000, 0xaccccccc};

  ZMIJ_CONST_DECL uint64_t threshold = 1e15;

#if ZMIJ_USE_NEON
  static constexpr int32_t neg10k = 0x10000 - 10000;

  using int32x4 = typename std::conditional<ZMIJ_MSC_VERSION != 0, int32_t[4],
                                            int32x4_t>::type;
  using int16x8 = typename std::conditional<ZMIJ_MSC_VERSION != 0, int16_t[8],
                                            int16x8_t>::type;

  uint64_t mul_const = 0xabcc77118461cefd;
  uint64_t hundred_million = 100000000;
  int32x4 multipliers32 = {div10k_sig, neg10k, div100_sig << 12, neg100_u32};
  int16x8 multipliers16 = {0xce0, neg10_u32};
#elif ZMIJ_USE_SSE
  // Ordered so the values used to format floats fit in a single cache line.
  // Read via aligned load (_mm_load_si128), so must be 16-byte aligned.
  alignas(16) uint128 div100 = splat32(div100_sig);
  uint128 div10 = splat16((1 << 16) / 10 + 1);
#  if ZMIJ_USE_SSE4_1
  uint128 neg100 = splat32(neg100_u32);
  uint128 neg10 = splat16((1 << 8) - 10);
  uint128 bswap = uint128{pack8(7, 6, 5, 4, 3, 2, 1, 0),
                          pack8(15, 14, 13, 12, 11, 10, 9, 8)};
#  else
  uint128 hundred = splat32(100);
  uint128 moddiv10 = splat16(10 * (1 << 8) - 1);
#  endif  // ZMIJ_USE_SSE4_1
  uint128 div10k = splat64(div10k_sig);
  uint128 neg10k = splat64(neg10k_u32);
  uint128 zeros = splat64(::zeros);
#endif    // ZMIJ_USE_SSE

  exp_string_table exp_strings =
      exp_string_table::enable ? exp_string_table::make() : exp_string_table();
  alignas(64) pow10_significand_table pow10_significands =
      pow10_significand_table::compress ? pow10_significand_table()
                                        : pow10_significand_table::make();
  fixed_layout_table fixed_layouts = fixed_layout_table::enable
                                         ? fixed_layout_table::make()
                                         : fixed_layout_table();
  float_shuffle_table float_shuffles = float_shuffle_table::enable
                                           ? float_shuffle_table::make()
                                           : float_shuffle_table();

  // Shuffle indices for SIMD digit shift. Offset 0 = identity, offset 1 =
  // shift left by 1 (drops the leading '0' of a 16-digit significand).
  unsigned char shift_shuffle[17] = {0, 1,  2,  3,  4,  5,  6,  7, 8,
                                     9, 10, 11, 12, 13, 14, 15, 0};

  float_pow10_table float_pow10s = float_pow10_table::enable
                                       ? float_pow10_table::make()
                                       : float_pow10_table();
};
alignas(64) constexpr data static_data = {};

#if ZMIJ_USE_NEON  // An optimized version for NEON by Dougall Johnson.

// Converts four numbers < 10000, one in each 32-bit lane, to BCD digits.
ZMIJ_INLINE auto to_bcd_4x4(int32x4_t efgh_abcd_mnop_ijkl,
                            const data& d) noexcept -> uint8x16_t {
  // Compiler barrier, or clang breaks the subsequent MLA into UADDW + MUL.
  ZMIJ_ASM(("" : "+w"(efgh_abcd_mnop_ijkl)));

  int32x4_t ef_ab_mn_ij =
      vqdmulhq_n_s32(efgh_abcd_mnop_ijkl, d.multipliers32[2]);
  int16x8_t gh_ef_cd_ab_op_mn_kl_ij = vreinterpretq_s16_s32(
      vmlaq_n_s32(efgh_abcd_mnop_ijkl, ef_ab_mn_ij, d.multipliers32[3]));
  int16x8_t high_10s =
      vqdmulhq_n_s16(gh_ef_cd_ab_op_mn_kl_ij, d.multipliers16[0]);
  return vreinterpretq_u8_s16(
      vmlaq_n_s16(gh_ef_cd_ab_op_mn_kl_ij, high_10s, d.multipliers16[1]));
}

ZMIJ_INLINE auto to_unshuffled_digits(uint64_t value, const data& d)
    -> uint8x16_t {
  uint64_t hundred_million = d.hundred_million;

  // Compiler barrier, or clang narrows the load to 32-bit and unpairs it.
  ZMIJ_ASM(("" : "+r"(hundred_million)));

  // abcdefgh = value / 100000000, ijklmnop = value % 100000000.
  uint64_t abcdefgh = uint64_t(umul128(value, d.mul_const) >> 90);
  uint64_t ijklmnop = value - abcdefgh * hundred_million;

  uint64x1_t ijklmnop_abcdefgh_64 = {ijklmnop << 32 | abcdefgh};
  int32x2_t abcdefgh_ijklmnop = vreinterpret_s32_u64(ijklmnop_abcdefgh_64);

  int32x2_t abcd_ijkl = vreinterpret_s32_u32(
      vshr_n_u32(vreinterpret_u32_s32(
                     vqdmulh_n_s32(abcdefgh_ijklmnop, d.multipliers32[0])),
                 9));
  int32x2_t efgh_abcd_mnop_ijkl_32 =
      vmla_n_s32(abcdefgh_ijklmnop, abcd_ijkl, d.multipliers32[1]);

  int32x4_t efgh_abcd_mnop_ijkl = vreinterpretq_s32_u32(
      vshll_n_u16(vreinterpret_u16_s32(efgh_abcd_mnop_ijkl_32), 0));
  return to_bcd_4x4(efgh_abcd_mnop_ijkl, d);
}

#elif ZMIJ_USE_SSE

using m128ptr = const __m128i*;

// Converts four numbers < 10000, one in each 32-bit lane, to BCD digits.
// Digits in each 32-bit lane will be in order for SSE2, reversed for SSE4.1.
ZMIJ_INLINE auto to_bcd_4x4(__m128i y, const data& d) noexcept -> __m128i {
  const __m128i div100 = _mm_load_si128(m128ptr(&d.div100));
  const __m128i div10 = _mm_load_si128(m128ptr(&d.div10));
#  if ZMIJ_USE_SSE4_1
  const __m128i neg100 = _mm_load_si128(m128ptr(&d.neg100));
  const __m128i neg10 = _mm_load_si128(m128ptr(&d.neg10));

  // _mm_mullo_epi32 is SSE 4.1
  __m128i z = _mm_add_epi32(
      y,
      _mm_mullo_epi32(neg100, _mm_srli_epi32(_mm_mulhi_epu16(y, div100), 3)));
  return _mm_add_epi16(z, _mm_mullo_epi16(neg10, _mm_mulhi_epu16(z, div10)));
#  else
  const __m128i hundred = _mm_load_si128(m128ptr(&d.hundred));
  const __m128i moddiv10 = _mm_load_si128(m128ptr(&d.moddiv10));

  __m128i y_div_100 = _mm_srli_epi16(_mm_mulhi_epu16(y, div100), 3);
  __m128i y_mod_100 = _mm_sub_epi16(y, _mm_mullo_epi16(y_div_100, hundred));
  __m128i z = _mm_or_si128(_mm_slli_epi32(y_mod_100, 16), y_div_100);
  return _mm_sub_epi16(_mm_slli_epi16(z, 8),
                       _mm_mullo_epi16(moddiv10, _mm_mulhi_epu16(z, div10)));
#  endif  // ZMIJ_USE_SSE4_1
}

// Converts value < 10**16 to BCD, in reverse order for SSE4.1.
ZMIJ_INLINE auto to_bcd16(uint64_t value, const data& d) noexcept -> __m128i {
  uint32_t hi = uint32_t(value / 100000000);
  uint32_t lo = uint32_t(value % 100000000);

  const __m128i div10k = _mm_load_si128(m128ptr(&d.div10k));
  const __m128i neg10k = _mm_load_si128(m128ptr(&d.neg10k));
  __m128i x = _mm_set_epi64x(hi, lo);
  __m128i y = _mm_add_epi64(
      x, _mm_mul_epu32(neg10k,
                       _mm_srli_epi64(_mm_mul_epu32(x, div10k), div10k_exp)));

  // Shuffle to ensure correctly ordered result from SSE2 path.
  if (!ZMIJ_USE_SSE4_1) y = _mm_shuffle_epi32(y, _MM_SHUFFLE(0, 1, 2, 3));

  return to_bcd_4x4(y, d);
}

#endif  // ZMIJ_USE_SSE

struct bcd_result {
  uint64_t bcd;
  int len;
};

[[ZMIJ_MAYBE_UNUSED]] auto to_bcd8(uint64_t abcdefgh) noexcept -> bcd_result {
  if (!ZMIJ_USE_SSE && !ZMIJ_USE_NEON) {
    // An optimization from Xiang JunBo.
    // Three steps BCD. Base 10000 -> base 100 -> base 10.
    // div and mod are evaluated simultaneously as, e.g.
    //   (abcdefgh / 10000) << 32 + (abcdefgh % 10000)
    //      == abcdefgh + (2**32 - 10000) * (abcdefgh / 10000)))
    // where the division on the RHS is implemented by the multiply + shift
    // trick and the fractional bits are masked away.
    uint64_t abcd_efgh =
        abcdefgh + neg10k_u32 * ((abcdefgh * div10k_sig) >> div10k_exp);
    uint64_t ab_cd_ef_gh =
        abcd_efgh +
        neg100_u32 * (((abcd_efgh * div100_sig) >> div100_exp) & 0x7f0000007f);
    uint64_t a_b_c_d_e_f_g_h =
        ab_cd_ef_gh + neg10_u32 * (((ab_cd_ef_gh * div10_sig) >> div10_exp) &
                                   0xf000f000f000f);
    uint64_t bcd = is_big_endian ? a_b_c_d_e_f_g_h : byteswap(a_b_c_d_e_f_g_h);
    return {bcd, count_trailing_nonzeros(bcd)};
  }

  const auto* d = &static_data;
  ZMIJ_ASM(("" : "+r"(d)));  // Load constants from memory.

#if ZMIJ_USE_NEON
  uint64_t abcd_efgh_64 =
      abcdefgh + neg10k_u32 * ((abcdefgh * div10k_sig) >> div10k_exp);
  int32x4_t abcd_efgh = vcombine_s32(
      vreinterpret_s32_u64(vcreate_u64(abcd_efgh_64)), vdup_n_s32(0));
  uint8x16_t digits_128 = to_bcd_4x4(abcd_efgh, *d);
  uint8x8_t digits = vget_low_u8(digits_128);
  uint64_t bcd = vget_lane_u64(vreinterpret_u64_u8(vrev64_u8(digits)), 0);
  return {bcd, count_trailing_nonzeros(bcd)};
#elif ZMIJ_USE_SSE4_1
  uint64_t abcd_efgh =
      abcdefgh + neg10k_u32 * ((abcdefgh * div10k_sig) >> div10k_exp);
  uint64_t unshuffled_bcd = uint64_t(
      _mm_cvtsi128_si64(to_bcd_4x4(_mm_set_epi64x(0, int64_t(abcd_efgh)), *d)));
  int len = unshuffled_bcd ? 8 - ctz(unshuffled_bcd) / 8 : 0;
  return {byteswap(unshuffled_bcd), len};
#elif ZMIJ_USE_SSE
  // Evaluate the 4-digit limbs and arrange them such that we get a result which
  // is in the correct order.
  uint64_t abcd_efgh =
      (abcdefgh << 32) -
      uint64_t((10000ull << 32) - 1) * ((abcdefgh * div10k_sig) >> div10k_exp);
  __m128i v = to_bcd_4x4(_mm_set_epi64x(0, int64_t(abcd_efgh)), *d);
#  if defined(__x86_64__) || defined(_M_X64)
  uint64_t bcd = uint64_t(_mm_cvtsi128_si64(v));
#  else
  uint64_t bcd = uint64_t(_mm_cvtsi128_si32(_mm_srli_si128(v, 4))) << 32 |
                 uint32_t(_mm_cvtsi128_si32(v));
#  endif
  return {bcd, count_trailing_nonzeros(bcd)};
#endif  // ZMIJ_USE_SSE
}

template <int num_bits> struct dec_digits {
  // `unshuffled` is the byte-reversed BCD vector used by write_float_simd.
#if ZMIJ_USE_NEON
  uint8x16_t unshuffled;
#elif ZMIJ_USE_SSE4_1
  __m128i unshuffled;
#endif
  uint64_t digits;
  int num_digits;
};

template <> struct dec_digits<64> {
#if ZMIJ_USE_NEON
  using digits_type = uint16x8_t;
#elif ZMIJ_USE_SSE
  using digits_type = __m128i;
#else
  using digits_type = uint128;
#endif
  digits_type digits;
  int num_digits;
};

// Converts a significand to decimal digits, removing trailing zeros. value has
// up to 17 decimal digits (16-17 for normals) for double (num_bits == 64) and
// up to 9 digits (8-9 for normals) for float.
template <int num_bits>
ZMIJ_INLINE auto to_digits(uint64_t value, const data& d) noexcept
    -> dec_digits<num_bits> {
#if !ZMIJ_USE_NEON && !ZMIJ_USE_SSE
  (void)d;
  uint32_t hi = uint32_t(value / 100000000);
  uint32_t lo = uint32_t(value % 100000000);
  auto hi_bcd = to_bcd8(hi);
  if (lo == 0) return {{zeros, hi_bcd.bcd + zeros}, hi_bcd.len};
  auto lo_bcd = to_bcd8(lo);
  return {{lo_bcd.bcd + zeros, hi_bcd.bcd + zeros}, 8 + lo_bcd.len};
#elif ZMIJ_USE_NEON
  auto unshuffled_digits = to_unshuffled_digits(value, d);
  uint8x16_t digits = vrev64q_u8(unshuffled_digits);
  uint16x8_t str = vaddq_u16(vreinterpretq_u16_u8(digits),
                             vreinterpretq_u16_s8(vdupq_n_s8('0')));
  uint16x8_t is_not_zero =
      vreinterpretq_u16_u8(vcgtzq_s8(vreinterpretq_s8_u8(digits)));
  uint64_t nonzero_mask =
      vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(is_not_zero, 4)), 0);
  return {str, 16 - (clz(nonzero_mask) >> 2)};
#else  // ZMIJ_USE_SSE
  __m128i bcd = to_bcd16(value, d);

  // Computed against current bcd (rather than the post-bswap bcd) so the mask
  // is derived in parallel with the shuffle on the SSE4.1 path.
  uint64_t mask =
      uint64_t(_mm_movemask_epi8(_mm_cmpgt_epi8(bcd, _mm_setzero_si128())));
  // Trailing zeros are in the low bits for SSE4.1, the high bits for SSE2.
  int len = ZMIJ_USE_SSE4_1 ? 16 - ctz(mask) : 64 - clz(mask);
#  if ZMIJ_USE_SSE4_1
  bcd = _mm_shuffle_epi8(bcd, _mm_load_si128(m128ptr(&d.bswap)));  // SSSE3
#  endif
  return {_mm_or_si128(bcd, _mm_load_si128(m128ptr(&d.zeros))), len};
#endif  // ZMIJ_USE_SSE
}

template <>
ZMIJ_INLINE auto to_digits<32>(uint64_t value, const data& d) noexcept
    -> dec_digits<32> {
#if ZMIJ_USE_SSE4_1
  // Inline to_bcd8's SSE4.1 body so we can return the unshuffled xmm too;
  // the exponential-notation path uses it to skip the bswap-via-gpr.
  uint64_t abcd_efgh =
      value + neg10k_u32 * ((value * div10k_sig) >> div10k_exp);
  __m128i bcd_xmm = to_bcd_4x4(_mm_set_epi64x(0, int64_t(abcd_efgh)), d);
  uint64_t unshuffled_bcd = uint64_t(_mm_cvtsi128_si64(bcd_xmm));
  int len = unshuffled_bcd ? 8 - ctz(unshuffled_bcd) / 8 : 0;
  return {bcd_xmm, byteswap(unshuffled_bcd) + zeros, len};
#elif ZMIJ_USE_NEON
  // Inline to_bcd8's NEON body so we can return the unshuffled vector too;
  // the exponential-notation path uses it to skip the simd->gpr->bswap->simd
  // roundtrip needed to materialize `digits`.
  uint64_t abcd_efgh =
      value + neg10k_u32 * ((value * div10k_sig) >> div10k_exp);
  int32x4_t input =
      vcombine_s32(vreinterpret_s32_u64(vcreate_u64(abcd_efgh)), vdup_n_s32(0));
  uint8x16_t unshuffled = to_bcd_4x4(input, d);
  uint64_t unshuffled_bcd =
      vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(unshuffled)), 0);
  int len = unshuffled_bcd ? 8 - ctz(unshuffled_bcd) / 8 : 0;
  return {unshuffled, byteswap(unshuffled_bcd) + zeros, len};
#else
  (void)d;
  auto result = to_bcd8(value);
  return {result.bcd + zeros, result.len};
#endif
}

// Writes `digits` to `buffer`, dropping the leading '0' when drop_leading_zero
// is set. On SIMD, folds the shift into the digit shuffle to avoid a
// dependent 16-byte memmove.
ZMIJ_INLINE void write_digits(char* buffer, dec_digits<64>::digits_type digits,
                              bool drop_leading_zero, const data& d) noexcept {
  if (!ZMIJ_USE_NEON && !ZMIJ_USE_SSE4_1) {
    (void)d;
    memcpy(buffer, &digits, sizeof(digits));
    memmove(buffer, buffer + drop_leading_zero, sizeof(digits));
    return;
  }
#if ZMIJ_USE_NEON
  uint8x16_t shuffle = vld1q_u8(d.shift_shuffle + drop_leading_zero);
  uint8x16_t shifted = vqtbl1q_u8(vreinterpretq_u8_u16(digits), shuffle);
  vst1q_u8(reinterpret_cast<uint8_t*>(buffer), shifted);
#elif ZMIJ_USE_SSE4_1
  __m128i shuffle = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(d.shift_shuffle + drop_leading_zero));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer),
                   _mm_shuffle_epi8(digits, shuffle));
#endif
}

ZMIJ_INLINE void write_digits(char* buffer, uint64_t digits,
                              bool drop_leading_zero, const data&) noexcept {
  unsigned shift = unsigned(drop_leading_zero) * 8;
  digits = is_big_endian ? digits << shift : digits >> shift;
  memcpy(buffer, &digits, sizeof(digits));
}

ZMIJ_INLINE auto write_float_simd(char* buffer, const dec_digits<32>& dig,
                                  int last_digit, bool has_last_digit,
                                  bool has_extra_digit, int dec_exp,
                                  const data& d) noexcept -> char* {
  // Inserted whole into lane 1: byte 0 of the entry lands at register byte
  // exp_pos (8), so the exp string fills exp_pos..exp_pos+3, its '.' and '0'
  // land at point_pos (13) and zero_pos (14), and its '0' at last_digit_pos
  // (12) only has the last digit added to it. The entry's length ends up in
  // byte 15, which no shuffle reads; the output length comes from the shuffle
  // entry.
  uint64_t exp_data = d.exp_strings.data[dec_exp + exp_string_table::offset];
  uint64_t tail = exp_data + (uint64_t(last_digit) << 32);
  (void)tail;
#if ZMIJ_USE_SSE4_1
  unsigned bcd_ctz = unsigned(ctz(uint64_t(_mm_cvtsi128_si64(dig.unshuffled))));
#elif ZMIJ_USE_NEON
  unsigned bcd_ctz =
      unsigned(ctz(vgetq_lane_u64(vreinterpretq_u64_u8(dig.unshuffled), 0)));
#else
  // Not reached: the shuffle table is disabled without SSE4.1 or NEON.
  (void)dig;
  unsigned bcd_ctz = 0;
#endif
  const unsigned char* row =
      d.float_shuffles.get_row(dec_exp, has_last_digit, has_extra_digit);
  // Leave only the trailing-zero offset to add before the load.
  ZMIJ_ASM(("" : "+r"(row)));
  auto entry = float_shuffle_table::get_entry(row, bcd_ctz);
#if ZMIJ_USE_SSE4_1
  __m128i ascii =
      _mm_or_si128(dig.unshuffled, _mm_load_si128(m128ptr(&d.zeros)));
  __m128i src = _mm_insert_epi64(ascii, int64_t(tail), 1);
  __m128i shuffle = _mm_load_si128(m128ptr(entry.shuffle));
  __m128i out = _mm_shuffle_epi8(src, shuffle);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer), out);
#elif ZMIJ_USE_NEON
  uint8x16_t ascii = vorrq_u8(dig.unshuffled, vdupq_n_u8('0'));
  uint8x16_t src = vreinterpretq_u8_u64(
      vsetq_lane_u64(tail, vreinterpretq_u64_u8(ascii), 1));
  uint8x16_t shuffle = vld1q_u8(entry.shuffle);
  uint8x16_t out = vqtbl1q_u8(src, shuffle);
  vst1q_u8(reinterpret_cast<uint8_t*>(buffer), out);
#endif
  return buffer + entry.length;
}

ZMIJ_INLINE auto write_float_simd(char*, const dec_digits<64>&, int, bool, bool,
                                  int, const data&) noexcept -> char* {
  return nullptr;
}

// Writes zero in fixed notation, e.g. "0.000" (or "0" when precision is 0).
ZMIJ_INLINE auto write_zero(char* buffer, int precision) noexcept -> char* {
  *buffer++ = '0';
  if (precision == 0) return buffer;
  *buffer = '.';
  memset(buffer + 1, '0', size_t(precision));
  return buffer + 1 + precision;
}

// Writes the exponent as 'e', a sign and at least two digits (e.g. e+05).
template <typename Float>
ZMIJ_INLINE auto write_exp(char* buffer, int dec_exp) noexcept -> char* {
  static_assert(float_traits<Float>::max_exponent10 < 1000, "");
  buffer = write2(buffer, 'e', dec_exp >= 0 ? '+' : '-');
  uint32_t abs_exp = dec_exp >= 0 ? uint32_t(dec_exp) : uint32_t(-dec_exp);
  if (float_traits<Float>::max_exponent10 >= 100) {
    uint32_t hi =
        uint32_t(use_umul128_hi64 ? umul128_hi64(abs_exp, 0x290000000000000)
                                  : (abs_exp * div100_sig) >> div100_exp);
    *buffer = char('0' + hi);  // hundreds (0-3)
    buffer += abs_exp >= 100;
    abs_exp -= hi * 100;
  }
  memcpy(buffer, digits2(abs_exp), 2);
  return buffer + 2;
}

#if ZMIJ_USE_SSE4_1
// Writes a double given its 15-16 leading digits (sig) and an optional last
// digit. dec_exp is the leading digit's exponent.
ZMIJ_INLINE auto write_double_simd(char* buffer, uint64_t sig, int last_digit,
                                   bool has_last_digit, bool has_extra_digit,
                                   int64_t dec_exp, const data& d) noexcept
    -> char* {
  using table = fixed_layout_table;
  uint64_t extra = has_extra_digit, last = has_last_digit;
  // Keep GCC from materializing each flag more than once.
  ZMIJ_ASM(("" : "+r"(extra), "+r"(last)));

  __m128i bcd = to_bcd16(sig, d);
  uint64_t mask =
      uint64_t(_mm_movemask_epi8(_mm_cmpgt_epi8(bcd, _mm_setzero_si128())));
  // The number of digits to drop: 0 if there is a last digit, otherwise the
  // last digit and all trailing zeros.
  int64_t num_dropped = ctz(mask * 2 + last);
  __m128i digits = _mm_or_si128(bcd, _mm_load_si128(m128ptr(&d.zeros)));

  uint64_t slot = uint64_t(dec_exp - float_traits<double>::min_fixed_dec_exp);
  if (slot < uint64_t(table::num_fixed)) {
    memcpy(buffer, &zeros, 8);  // For dec_exp < 0.
    const auto* layout_ptr = &d.fixed_layouts.data[slot];
    // Keep GCC from recomputing the entry address for each load.
    ZMIJ_ASM(("" : "+r"(layout_ptr)));
    const auto& layout = *layout_ptr;
    char* start = buffer;
    buffer += layout.start_pos;
    __m128i shuffle = _mm_load_si128(m128ptr(&layout.shuffle[extra]));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer),
                     _mm_shuffle_epi8(digits, shuffle));
    // The point can push the last BCD digit outside of the vector.
    int tail = _mm_cvtsi128_si32(digits);
    memcpy(buffer + 16, &tail, 4);
    start[layout.point_pos] = '.';
    // The last digit can be in the integer part even if it is not significant.
    buffer[layout.last_digit_pos[extra]] =
        char('0' + (-int(last) & last_digit));
    return buffer + (layout.end_pos + 15)[int64_t(extra) - num_dropped];
  }

  // "1.2345e+20" starts like fixed "1.2345", so use the dec_exp == 0 layout.
  const auto& layout =
      d.fixed_layouts.data[-float_traits<double>::min_fixed_dec_exp];
  __m128i shuffle = _mm_load_si128(m128ptr(&layout.shuffle[extra]));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(buffer),
                   _mm_shuffle_epi8(digits, shuffle));
  int tail = _mm_cvtsi128_si32(digits);
  memcpy(buffer + 16, &tail, 4);
  buffer[1] = '.';
  buffer[16 + extra] = char('0' + last_digit);
  buffer += (layout.end_pos + 15)[int64_t(extra) - num_dropped];
  if (!exp_string_table::enable) return write_exp<double>(buffer, int(dec_exp));
  uint64_t exp_data = d.exp_strings.data[dec_exp + exp_string_table::offset];
  memcpy(buffer, &exp_data, 8);
  return buffer + (exp_data >> 56);
}
#endif  // ZMIJ_USE_SSE4_1

// Writes num_digits significant digits in scientific form, d[.ddd]e±EE
// (trailing zeros kept), from the top 16 BCD digits `digits` and low two digits
// lo. dec_exp is the leading digit's exponent.
template <typename Float>
ZMIJ_INLINE auto write_scientific_digits(char* buffer,
                                         dec_digits<64>::digits_type digits,
                                         unsigned lo, int num_digits,
                                         int dec_exp) noexcept -> char* {
  memcpy(buffer + 1, &digits, 16);
  memcpy(buffer + 17, digits2(lo), 2);
  buffer[0] = buffer[1];
  buffer[1] = '.';  // Overwritten by the exponent when num_digits is 1.
  return write_exp<Float>(buffer + num_digits + (num_digits > 1), dec_exp);
}

struct shortest_decimal {
  uint64_t sig;
  dec_exp_type exp;
  int last_digit ZMIJ_DEFAULT(0);
  bool has_last_digit ZMIJ_DEFAULT(false);
};

// Here be 🐉s.
// Converts a binary FP number bin_sig * 2**bin_exp to the shortest decimal
// representation, where bin_exp = raw_exp - exp_offset. The smallest normal may
// be passed as irregular without affecting the result.
template <typename Float, typename UInt>
ZMIJ_INLINE auto to_decimal(UInt bin_sig, int64_t raw_exp, bool regular,
                            const data& d) noexcept -> shortest_decimal {
  using traits = float_traits<Float>;
  int64_t bin_exp = raw_exp - traits::exp_offset;
  constexpr int num_bits = std::numeric_limits<UInt>::digits;
  constexpr int extra_shift = exp_shift_table::extra_shift;

  if ZMIJ_UNLIKELY (!regular) {
    int dec_exp = compute_dec_exp(int(bin_exp), false);
    signed char exp_shift =
        compute_exp_shift(int(bin_exp), dec_exp + 1);  // [-2, 1]
    uint128 pow10 = d.pow10_significands[-dec_exp - 1];
    // bin_sig is just the implicit bit, so multiplying pow10 by it is a shift.
    unsigned char frac_shift = uint8_t(exp_shift + traits::num_sig_bits);
    uint64_t fractional = pow10.hi << frac_shift;
    // For float, pow10.hi alone suffices, as checked for every power of two.
    if (num_bits == 64) fractional |= pow10.lo >> (64 - frac_shift);

    uint64_t half_ulp = pow10.hi >> (1 - exp_shift);
    // The value is half_ulp * 2**(num_sig_bits + 1) in units of 2**-64.
    uint64_t integral = half_ulp >> (63 - traits::num_sig_bits);
    bool round_up = half_ulp > ~uint64_t(0) - fractional;
    bool round_down = (half_ulp >> 1) > fractional;
    integral += round_up;

    int digit = int(umul128_add_hi64(fractional, 10, (uint64_t(1) << 63) - 1));
    // ceil(y * 10 / 2**64) for y = fractional - half_ulp / 2, as floor + 1:
    // they differ only for y = 0 or 2**63, which no power of two hits.
    int lo = int(umul128_hi64(fractional - (half_ulp >> 1), 10)) + 1;
    if (digit < lo) digit = lo;
    return {integral, dec_exp, digit, (round_up + round_down) == 0};
  }

  constexpr uint64_t log10_2_sig = 78913;
  constexpr int log10_2_exp = 18;
  dec_exp_type dec_exp =
      use_umul128_hi64 ? int(umul128_hi64(uint64_t(bin_exp),
                                          log10_2_sig << (64 - log10_2_exp)))
                       : compute_dec_exp(dec_exp_type(bin_exp));
  // Force a register for indexing: 32-bit for sxtw addressing on AArch64, where
  // GCC does it unforced and is faster without the barrier.
  if (ZMIJ_CLANG_VERSION || !ZMIJ_AARCH64) ZMIJ_ASM(("" : "+r"(dec_exp)));
  unsigned char shift = uint8_t(
      exp_shift_table::enable
          ? d.exp_shifts.data[bin_exp + float_traits<double>::exp_offset]
          : 1 - compute_exp_shift(int(bin_exp), int(dec_exp) + 1));
  uint64_t even = 1 - (bin_sig & 1);

  if (num_bits == 32) {
    constexpr int float_extra_shift = 32;
    // A register base lets AArch64 index the load by raw_exp with no add.
    const uint64_t* pow10s = d.float_pow10s.data;
    if (ZMIJ_AARCH64) ZMIJ_ASM(("" : "+r"(pow10s)));
    uint64_t pow10_hi = float_pow10_table::enable
                            ? pow10s[raw_exp]
                            : d.pow10_significands[-dec_exp - 1].hi;
    uint64_t p = umul128_hi64(
        pow10_hi, (uint64_t(bin_sig) << (float_extra_shift + 1)) >> shift);

    uint64_t integral = p >> float_extra_shift;
    // 32 bits suffice for the rounding checks, as float-check verifies.
    uint32_t fractional = uint32_t(p);

    // Fits: shift is at least 1, so (pow10_hi >> 32) >> shift < 2**31.
    uint32_t half_ulp = uint32_t((pow10_hi >> 32 >> shift) + even);
    bool round_up = uint32_t(fractional + half_ulp) < fractional;
    bool round_down = half_ulp > fractional;
    integral += round_up;

    uint32_t offset = d.float_digit_offsets[fractional >> 28];
    int digit = int(uint32_t(fractional + offset) >> 28);
    return {integral, dec_exp, digit, (round_up + round_down) == 0};
  }

  // An optimization by Xiang JunBo:
  // Scale by 10**(-dec_exp-1) to directly produce the shorter candidate
  // (15-16 digits), deriving the extra digit from the fractional part.
  // This eliminates division by 10 from the critical path.
  //
  // value = 5.0507837461e-27
  // next  = 5.0507837461000010e-27
  //
  // c = integral.fractional' = 5050783746100000.3153987... (value)
  //                            5050783746100001.0328635... (next)
  //                 half_ulp =                0.3587324...
  //
  // fractional = fractional' * 2**64 = 5818079786399166407
  //
  //    5050783746100000.0       c                        5050783746100001.0
  //            d0             d1|  u1                            u0
  // ──┬────┬────┼────┬────┬────┼*───┼────┬────┬────┬────┬────┬────┼─*──┬───
  //  .8   .9   .0   .1   .2   .3   .4   .5   .6   .7   .8   .9   .0 | .1
  //           └─────────────────┬─────────────────┘                next
  //                            1ulp
  //
  // d0 - shorter underestimate, u0 - shorter overestimate
  // d1 - longer underestimate,  u1 - longer overestimate
  uint128 pow10 = d.pow10_significands[-dec_exp - 1];
  uint128 p = umul192_hi128(pow10.hi, pow10.lo,
                            (bin_sig << (extra_shift + 1)) >> shift);

  uint64_t integral = p.hi >> extra_shift;
  uint64_t fractional = p.hi << (64 - extra_shift) | p.lo >> extra_shift;

  uint64_t half_ulp = (pow10.hi >> shift) + even;
  uint64_t upper = fractional + half_ulp;
  integral += upper < fractional;  // Compute integral before digit.
  // The last digit is kept iff half_ulp <= fractional < 2**64 - half_ulp,
  // which the wrapped sum folds into one comparison as half_ulp < 2**63.
  bool has_last_digit = upper >= 2 * half_ulp;

  // Derive the extra digit from the fractional part (parallel with rounding),
  // indexing digit_offsets by its top 4 bits, read from p.hi alone.
  uint64_t offset = d.digit_offsets[(p.hi >> (extra_shift - 4)) & 15];
  int digit = int((fractional + offset) >> 60);
  return {integral, dec_exp, digit, has_last_digit};
}

struct scaled_value {
  uint64_t integral;
  uint64_t fraction;
  uint64_t fraction_tail;
};

// Scales bin_sig * 2**bin_exp by 10**-dec_exp, retaining the fractional part.
template <typename Float>
ZMIJ_INLINE auto scale(uint64_t bin_sig, int bin_exp, int dec_exp) noexcept
    -> scaled_value {
  constexpr int shift = 64 - float_traits<Float>::digits;
  int point_shift = shift - compute_exp_shift(bin_exp, dec_exp);
  assert(point_shift >= 1 && point_shift < 64);
  uint128 pow10 = static_data.pow10_significands[-dec_exp];
  uint128 p = umul192_hi128(pow10.hi, pow10.lo + 1, uint64_t(bin_sig) << shift);
  return {p.hi >> point_shift, p.hi << (64 - point_shift), p.lo};
}

// Rounds a retained fixed-point value to nearest, ties to even.
ZMIJ_INLINE auto round_even(scaled_value value) noexcept -> uint64_t {
  constexpr uint64_t half = uint64_t(1) << 63;
  // tie_up decides a fraction of exactly half: round up if the tail below it
  // is nonzero (above the midpoint, not a tie), or on a true tie if the
  // integral is odd. Adding half - 1 + tie_up to the fraction then carries out
  // exactly when rounding up: for a fraction above half, or equal to it with
  // tie_up set.
  uint64_t tie_up = (value.integral & 1) | (value.fraction_tail != 0);
  uint64_t sum = value.fraction + (half - 1 + tie_up);
  return value.integral + (sum < value.fraction);
}

// A value rounded to `precision` significant digits.
struct precision_decimal {
  uint64_t sig;  // precision significant digits, zero-padded right to 18.
  int lead_exp;  // Leading digit's decimal exponent.
};

// Converts a binary FP number bin_sig * 2**bin_exp to a correctly rounded
// decimal with `precision` significant digits.
template <typename Float>
ZMIJ_INLINE auto to_decimal(uint64_t bin_sig, int bin_exp,
                            int precision) noexcept -> precision_decimal {
  constexpr int num_sig_bits = float_traits<Float>::num_sig_bits;
  int dec_exp = compute_dec_exp(bin_exp + num_sig_bits) - (precision - 1);
  scaled_value scaled = scale<Float>(bin_sig, bin_exp, dec_exp);
  uint64_t dec_sig = round_even(scaled);

  if (dec_sig >= pow10s[precision]) {
    // Round one decimal place coarser; the fraction disambiguates a trailing 5.
    dec_sig = scaled.integral / 10;
    uint64_t last_digit = scaled.integral - dec_sig * 10;
    // tie_up decides a last digit of exactly 5: round up if anything nonzero
    // lies below it (above the midpoint, not a tie), or on a true tie if
    // dec_sig is odd. For any other last digit it does not change the result.
    uint64_t tie_up =
        (dec_sig & 1) | ((scaled.fraction | scaled.fraction_tail) != 0);
    dec_sig += last_digit + tie_up > 5;
    ++dec_exp;
  }
  return {dec_sig * pow10s[18 - precision], dec_exp + precision - 1};
}

// Writes bin_sig * 2**bin_exp in fixed notation with `precision` fractional
// digits, correctly rounded (ties to even) via exact big-integer arithmetic.
auto write_fixed_big(char* buffer, uint64_t bin_sig, int bin_exp,
                     int precision) noexcept -> char* {
  uint128_t product = umul128(bin_sig, pow10s[precision]);
  uint32_t limbs[float_traits<double>::big_limbs];
  bigint n(bin_exp < 0 ? shr_round_even(product, -bin_exp) : product, limbs,
           float_traits<double>::big_limbs);
  if (bin_exp >= 0) n.shl(bin_exp);

  // n <= round(DBL_MAX * 10**18): DBL_MAX has 309 integer digits and precision
  // adds at most 18 more.
  char digits[309 + 18];
  char* p = write_digits(n, digits + sizeof(digits));
  int num_digits = int(digits + sizeof(digits) - p);

  // Place the decimal point `precision` digits from the right.
  if (num_digits > precision) {
    int num_int_digits = num_digits - precision;
    memcpy(buffer, p, size_t(num_int_digits));
    if (precision == 0) return buffer + num_int_digits;
    buffer[num_int_digits] = '.';
    memcpy(buffer + num_int_digits + 1, p + num_int_digits, size_t(precision));
    return buffer + num_int_digits + 1 + precision;
  }
  write2(buffer, '0', '.');  // |value| < 1: "0." + leading zeros + digits.
  int lead_zeros = precision - num_digits;
  memset(buffer + 2, '0', size_t(lead_zeros));
  memcpy(buffer + 2 + lead_zeros, p, size_t(num_digits));
  return buffer + 2 + lead_zeros + num_digits;
}

// 10**dec_exp for dec_exp in [-342, -308] is 10**(dec_exp + 71) * 10**-71
// rounded down, plus bit dec_exp + 342, as those powers are below the table.
constexpr uint64_t low_pow10_fixups = 0x6f8e673eb;

ZMIJ_NOINLINE auto compute_low_pow10(int dec_exp) noexcept -> uint128 {
  assert(dec_exp >= -342 && dec_exp < -307);
  uint128 a = static_data.pow10_significands[dec_exp + 71];
  uint128 b = static_data.pow10_significands[-71];
  uint128_t lo_lo = umul128(a.lo, b.lo), lo_hi = umul128(a.lo, b.hi);
  uint128_t hi_lo = umul128(a.hi, b.lo), hi_hi = umul128(a.hi, b.hi);
  uint128_t mid =
      uint128_t(uint64_t(lo_hi)) + uint64_t(hi_lo) + uint64_t(lo_lo >> 64);
  uint128_t top = hi_hi + uint64_t(lo_hi >> 64) + uint64_t(hi_lo >> 64) +
                  uint64_t(mid >> 64);
  uint64_t r1 = uint64_t(mid), r2 = uint64_t(top), r3 = uint64_t(top >> 64);
  if ((r3 >> 63) == 0) {
    r3 = r3 << 1 | r2 >> 63;
    r2 = r2 << 1 | r1 >> 63;
  }
  uint64_t lo = r2 + ((low_pow10_fixups >> (dec_exp + 342)) & 1);
  return {r3 + (lo < r2), lo};
}

// Returns the 128-bit significand of 10**dec_exp rounded down for dec_exp in
// [-342, 341].
ZMIJ_INLINE auto get_pow10(int dec_exp) noexcept -> uint128 {
  if (dec_exp < -307) return compute_low_pow10(dec_exp);
  return static_data.pow10_significands[dec_exp_type(dec_exp)];
}

// floor(log2(10**dec_exp)) for dec_exp in [-399, 399].
constexpr auto log2_pow10(int64_t dec_exp) noexcept -> int64_t {
  return (dec_exp * 217706) >> 16;
}

// dec_sig * 10**dec_exp rounds to zero below min_dec_exp and overflows above
// max_dec_exp for any nonzero dec_sig < 2**64.
constexpr int min_dec_exp = -342, max_dec_exp = 308;
constexpr uint64_t inf_bits = uint64_t(float_traits<double>::exp_mask)
                              << float_traits<double>::num_sig_bits;

// Set in a to_binary result for a truncated significand if the dropped digits
// may round it up to the next double.
constexpr uint64_t needs_exact = uint64_t(1) << 63;

// Handles the cases to_binary punts on: a product within a unit of a midpoint
// and a subnormal or infinite result.
ZMIJ_NOINLINE auto to_binary_slow(uint64_t norm_sig, int64_t dec_exp,
                                  int lz) noexcept -> uint64_t {
  using traits = float_traits<double>;
  uint128 pow10 = get_pow10(int(dec_exp));
  // hi:lo is floor(norm_sig * pow10 / 2**64), less than two units below the
  // true value. test/read-cert.py shows that it's on a midpoint or one below
  // only if the true value is exactly the midpoint.
  uint128 top = umul192_hi128(pow10.hi, pow10.lo, norm_sig);
  uint64_t hi = top.hi, lo = top.lo;
  int upper = int(hi >> 63);
  int shift = upper + 61 - traits::num_sig_bits;
  int64_t exp = log2_pow10(dec_exp) + upper - lz + 63 + traits::exp_bias;
  if (exp >= traits::exp_mask) return inf_bits;
  if (exp <= 0) {  // A subnormal rounds at a higher bit.
    // At most half the smallest subnormal, which ties to zero.
    if (1 - exp >= 64 - shift) return 0;
    shift += int(1 - exp);
    exp = 1;
  }
  uint64_t sig = hi >> shift;  // The significand and the round bit.
  uint64_t below = hi & ((uint64_t(1) << shift) - 1);
  uint64_t lower = (uint64_t(exp - 1) << traits::num_sig_bits) + (sig >> 1);
  bool tie = (sig & 1) == 0
                 ? below == (uint64_t(1) << shift) - 1 && lo == ~uint64_t(0)
                 : below == 0 && lo == 0;
  return lower + (tie ? lower & 1 : sig & 1);
}

// Converts nonzero dec_sig * 10**dec_exp (dec_exp in range) to bits with one
// multiply (Eisel-Lemire); >= inf_bits on overflow. If `truncated`, dec_sig
// has 19 digits and nonzero digits after them were dropped; see needs_exact.
ZMIJ_INLINE auto to_binary(uint64_t dec_sig, int64_t dec_exp,
                           bool truncated) noexcept -> uint64_t {
  using traits = float_traits<double>;
  int lz = clz(dec_sig);
  uint64_t norm_sig = dec_sig << lz;
  uint64_t hi = uint64_t(umul128(norm_sig, get_pow10(int(dec_exp)).hi) >> 64);
  int upper = int(hi >> 63);
  int shift = upper + 61 - traits::num_sig_bits;  // Bits below the round bit.
  int64_t exp = log2_pow10(dec_exp) + upper - lz + 63 + traits::exp_bias;
  // The true value is less than 2 units above hi, or 18 if truncated: lz <= 4
  // then, and the dropped digits add less than 2**lz. So only hi on a midpoint
  // (the round bit set and zeros below it) or this close below is ambiguous.
  uint64_t max_below = truncated ? 17 : 1;
  uint64_t round_bits = hi & ((uint64_t(2) << shift) - 1);
  uint64_t half = uint64_t(1) << shift;
  // A subnormal or infinite result fails the exponent check.
  if ZMIJ_UNLIKELY (round_bits - (half - max_below) <= max_below ||
                    uint64_t(exp - 1) >= uint64_t(traits::exp_mask - 1)) {
    uint64_t bits = to_binary_slow(norm_sig, dec_exp, lz);
    if (!truncated || bits == inf_bits) return bits;
    // The value rounds like dec_sig unless dec_sig + 1 rounds differently.
    int next_lz = clz(dec_sig + 1);
    uint64_t next = to_binary_slow((dec_sig + 1) << next_lz, dec_exp, next_lz);
    return next != bits ? bits | needs_exact : bits;
  }
  return (uint64_t(exp - 1) << traits::num_sig_bits) +
         (((hi >> shift) + 1) >> 1);
}

// Enough digits to decide any midpoint, which has at most 767 significant
// digits, plus one for the rest.
constexpr int max_exact_digits = 800;
// Holds a side of the exact comparison: about max(10**801, 2**54 * 5**1124).
constexpr int exact_limbs = 90;

// Like to_binary, but also for zero and any dec_exp.
ZMIJ_INLINE auto to_bits(uint64_t dec_sig, int64_t dec_exp,
                         bool truncated) noexcept -> uint64_t {
  if (dec_sig == 0 || dec_exp < min_dec_exp) return 0;
  if (dec_exp > max_dec_exp) return inf_bits;
  return to_binary(dec_sig, dec_exp, truncated);
}

// A range of decimal digits.
struct digit_range {
  const char* first;
  const char* last;
};

// Returns b or the next double up, whichever the significand with `integer`
// and `fraction` digits times 10**e rounds to, given that it's one of them.
ZMIJ_NOINLINE auto round_exact(digit_range integer, digit_range fraction,
                               int64_t e, uint64_t b) noexcept -> uint64_t {
  using traits = float_traits<double>;
  uint32_t limbs[exact_limbs];
  bigint d(0, limbs, exact_limbs);
  int num_digits = 0;
  uint32_t group = 0;
  int group_size = 0;
  bool sticky = false;
  digit_range ranges[] = {integer, fraction};
  for (digit_range range : ranges) {
    for (const char* p = range.first; p != range.last; ++p) {
      uint32_t digit = uint32_t(*p - '0');
      if (num_digits == 0 && digit == 0) continue;
      if (num_digits == max_exact_digits) {
        ++e;
        sticky |= digit != 0;
        continue;
      }
      ++num_digits;
      group = group * 10 + digit;
      if (++group_size < 9) continue;
      d.mul(1000000000);
      d.add(group);
      group = 0;
      group_size = 0;
    }
  }
  if (group_size != 0) {
    d.mul(uint32_t(pow10s[group_size]));
    d.add(group);
  }
  if (sticky) {
    d.mul(10);
    d.add(1);
    --e;
  }
  uint64_t raw_exp = b >> traits::num_sig_bits;
  uint64_t sig = b & (traits::implicit_bit - 1);
  int64_t bin_exp = 1 - traits::exp_offset;
  if (raw_exp != 0) {
    sig |= traits::implicit_bit;
    bin_exp = int64_t(raw_exp) - traits::exp_offset;
  }
  // Compare d * 10**e with the midpoint (2 * sig + 1) * 2**(bin_exp - 1).
  uint32_t mid_limbs[exact_limbs];
  bigint mid(2 * sig + 1, mid_limbs, exact_limbs);
  if (e >= 0)
    d.mul_pow5(int(e));
  else
    mid.mul_pow5(int(-e));
  int64_t shift = bin_exp - 1 - e;
  if (shift >= 0)
    mid.shl(int(shift));
  else
    d.shl(int(-shift));
  int cmp = d.compare(mid);
  return cmp < 0 ? b : cmp > 0 ? b + 1 : b + (b & 1);
}

// Stores rather than returns a double so that clang keeps the bits in integer
// registers instead of moving them to floating-point ones.
ZMIJ_INLINE void store_bits(uint64_t bits, bool negative,
                            double& value) noexcept {
  bits |= uint64_t(negative) << 63;
  memcpy(&value, &bits, sizeof(value));
}

inline auto is_digit(char c) noexcept -> bool { return unsigned(c - '0') < 10; }

// Loads 8 characters as digit values, the first in the lowest byte. Other
// characters get values above 9.
inline auto load_digits8(const char* p) noexcept -> uint64_t {
  uint64_t chars = 0;
  memcpy(&chars, p, 8);
  if (is_big_endian) chars = byteswap(chars);
  return chars ^ 0x3030303030303030;
}

// Like load_digits8 for 4 characters on a little-endian target.
inline auto load_digits4(const char* p) noexcept -> uint32_t {
  uint32_t chars = 0;
  memcpy(&chars, p, 4);
  return chars ^ 0x30303030;
}

// Returns the top bit of each byte above 9 in digits loaded as above. A carry
// only goes up, so the lowest set bit marks the first non-digit.
inline auto non_digits(uint64_t digits) noexcept -> uint64_t {
  return (digits | (digits + 0x7676767676767676)) & 0x8080808080808080;
}

// Returns the number with 8 digit values, the first in the lowest byte.
inline auto eight_digits_value(uint64_t digits) noexcept -> uint64_t {
  // Combine adjacent digits into pairs, then the pairs into one number.
  uint64_t pairs = digits * 10 + (digits >> 8);
  constexpr uint64_t mask = 0x000000ff000000ff;
  uint64_t a = (pairs & mask) * ((uint64_t(1000000) << 32) + 100);
  uint64_t b = ((pairs >> 16) & mask) * ((uint64_t(10000) << 32) + 1);
  return (a + b) >> 32;
}

// Erases the point at the byte whose top bit `mark` has in digits loaded as
// above by shifting the digits before it over it, which puts a zero first.
inline auto erase_point(uint64_t digits, uint64_t mark) noexcept -> uint64_t {
  uint64_t keep = ~((mark >> 7) - 1) << 8;
  return (digits & keep) | ((digits << 8) & ~keep);
}

// Like eight_digits_value for 4 digit values.
inline auto four_digits_value(uint32_t digits) noexcept -> uint32_t {
  uint32_t pairs = (digits * 10 + (digits >> 8)) & 0xff00ff;
  return (pairs * 0x640001) >> 16;
}

// Appends the digits at p to dec_sig, which wraps around past 19 digits.
// Returns a pointer past them.
inline auto scan_digits(const char* p, const char* last,
                        uint64_t& dec_sig) noexcept -> const char* {
  while (last - p >= 8) {
    uint64_t digits = load_digits8(p);
    if (non_digits(digits) != 0) break;
    dec_sig = dec_sig * 100000000 + eight_digits_value(digits);
    p += 8;
  }
  for (; p != last && is_digit(*p); ++p)
    dec_sig = dec_sig * 10 + uint64_t(*p - '0');
  return p;
}

// Reads a significand of n characters at p, up to 19 digits with an optional
// point, with loads at fixed offsets instead of a loop. Subtracts the number of
// digits after the point from dec_exp. Returns false for anything else.
// Little-endian only.
ZMIJ_INLINE auto read_significand(const char* p, int n, uint64_t& dec_sig,
                                  int& dec_exp) noexcept -> bool {
  if (n <= 3) {  // d, dd, ddd or d.d
    unsigned a = unsigned(p[0] - '0'), b = unsigned(p[n / 2] - '0');
    unsigned c = unsigned(p[n - 1] - '0');
    bool point = n == 3 && p[1] == '.';
    if (a > 9 || c > 9 || (b > 9 && !point)) return false;
    dec_sig = n == 1 ? a : n == 2 || point ? a * 10 + c : a * 100 + b * 10 + c;
    dec_exp -= int(point);
    return true;
  }
  if (n == 4) {
    uint32_t digits = load_digits4(p);
    if (non_digits(digits) == 0) {
      dec_sig = four_digits_value(digits);
      return true;
    }
  }
  if (n > 20) return false;
  if (n >= 17) {
    uint64_t head = load_digits4(p);
    uint64_t mark = non_digits(head);
    if (mark != 0) {
      // A point in the first 4 characters: erase it and right-pad the rest
      // with zeros to 20 digits.
      uint64_t mid = load_digits8(p + 4);
      uint64_t tail = load_digits8(p + n - 8) >> (8 * (20 - n));
      int point = ctz(mark) / 8;
      if (((mark & (mark - 1)) | non_digits(mid) | non_digits(tail)) != 0 ||
          p[point] != '.')
        return false;
      head = erase_point(head, mark);
      dec_sig =
          four_digits_value(uint32_t(head)) * uint64_t(10000000000000000) +
          eight_digits_value(mid) * 100000000 + eight_digits_value(tail);
      dec_exp -= 19 - point;
      return true;
    }
  } else if (p[1] == '.') {
    // d.ddd: shift the units digit over the point and right-pad the fraction
    // with zeros to 16 digits.
    uint64_t x = n <= 8 ? load_digits4(p) | (uint64_t(load_digits4(p + n - 4))
                                             << (8 * (n - 4)))
                        : load_digits8(p);
    uint64_t y = n <= 8 ? 0 : load_digits8(p + n - 8) >> (8 * (16 - n));
    x = (x & ~uint64_t(0xffff)) | ((x & 0xff) << 8);
    if ((non_digits(x) | non_digits(y)) != 0) return false;
    dec_sig = eight_digits_value(x) * 100000000 + eight_digits_value(y);
    dec_exp -= 14;
    return true;
  }
  // Right-align up to 8 characters after zeros, or take the first 8.
  uint64_t x = n <= 8 ? (uint64_t(load_digits4(p)) << (8 * (8 - n))) |
                            (uint64_t(load_digits4(p + n - 4)) << 32)
                      : load_digits8(p);
  uint64_t mark = non_digits(x);
  if (mark != 0) {
    int point = ctz(mark) / 8;
    if ((mark & (mark - 1)) != 0 || ((x >> (8 * point)) & 0xff) != ('.' ^ '0'))
      return false;
    x = erase_point(x, mark);
    dec_exp -= (n <= 8 ? 7 : n - 1) - point;
  } else if (n > 19) {
    return false;
  }
  uint64_t value = eight_digits_value(x);
  if (n > 8) {
    // The rest: up to 8 characters right-aligned after zeros, then 8 more.
    int k = (n - 9) % 8 + 1;
    uint64_t y = load_digits8(p + k) & (~uint64_t(0) << (8 * (8 - k)));
    uint64_t z = n > 16 ? load_digits8(p + n - 8) : 0;
    if ((non_digits(y) | non_digits(z)) != 0) return false;
    value = value * pow10s[n - 8] +
            (n > 16 ? eight_digits_value(y) * 100000000 + eight_digits_value(z)
                    : eight_digits_value(y));
  }
  dec_sig = value;
  return true;
}

// Reads a number of up to 25 characters that fills [p, last): a significand
// as above with an optional e±dd or e±ddd exponent. Returns false for anything
// else.
ZMIJ_INLINE auto read_short(const char* p, const char* last, uint64_t& dec_sig,
                            int& dec_exp) noexcept -> bool {
  dec_exp = 0;
  if (read_significand(p, int(last - p), dec_sig, dec_exp)) return true;
  // Retry without an exponent at the end, which most short numbers lack.
  if (last - p < 5) return false;
  int three = (last[-5] | 0x20) == 'e';
  const char* e = last - 4 - three;
  unsigned sign = unsigned(e[1] - '+');  // 0 for '+' and 2 for '-'.
  unsigned a = unsigned(e[2] - '0') * unsigned(three);
  unsigned b = unsigned(last[-2] - '0'), c = unsigned(last[-1] - '0');
  if ((*e | 0x20) != 'e' || ((sign & ~2u) | (a > 9) | (b > 9) | (c > 9)) ||
      e == p)
    return false;
  dec_exp = (1 - int(sign)) * int(a * 100 + b * 10 + c);
  return read_significand(p, int(e - p), dec_sig, dec_exp);
}

// Returns the end of the number at p: the first of the 32 bytes at p, which
// must all be readable, that isn't 'e', 'E' or in ['+', '9'] other than ','.
// Returns nullptr if there's none. Little-endian only.
inline auto find_number_end(const char* p) noexcept -> const char* {
  constexpr uint64_t ones = 0x0101010101010101, high = ones * 0x80;
  auto zero_bytes = [=](uint64_t x) { return (x - ones) & ~x; };
  for (int i = 0; i < 32; i += 8) {
    uint64_t chars = 0;
    memcpy(&chars, p + i, 8);
    // The top bit of each such byte. Borrows and carries only go up from such
    // a byte or an 'e', so the lowest set bit is exact, except after an 'e'
    // where read_short then fails.
    uint64_t outside =
        (chars - ones * '+') | (chars + ones * (0x7f - '9')) | chars;
    uint64_t ends = (outside | zero_bytes(chars ^ (ones * ','))) &
                    ~zero_bytes((chars | (ones * 0x20)) ^ (ones * 'e')) & high;
    if (ends != 0) return p + i + ctz(ends) / 8;
  }
  return nullptr;
}

// Parses "inf", "infinity", "nan" or "nan(chars)", ignoring case, at p.
// Returns past it, or `first` if there's none.
ZMIJ_NOINLINE auto parse_inf_nan(const char* first, const char* p,
                                 const char* last, bool negative,
                                 double& value) noexcept -> const char* {
  auto matches = [=](const char* s, const char* lower, int n) {
    if (last - s < n) return false;
    for (int i = 0; i < n; ++i) {
      if ((s[i] | 0x20) != lower[i]) return false;
    }
    return true;
  };
  bool nan = matches(p, "nan", 3);
  if (!nan && !matches(p, "inf", 3)) return first;
  store_bits(inf_bits | (nan ? float_traits<double>::implicit_bit >> 1 : 0),
             negative, value);
  p += 3;
  if (!nan) return matches(p, "inity", 5) ? p + 5 : p;
  if (p == last || *p != '(') return p;
  for (const char* s = p + 1; s != last; ++s) {
    if (*s == ')') return s + 1;
    if (!is_digit(*s) && unsigned((*s | 0x20) - 'a') >= 26 && *s != '_') break;
  }
  return p;
}

// Parses an exponent at p, if any, adding it to exp. Returns past it, or p if
// there's none.
inline auto parse_exponent(const char* p, const char* last,
                           int64_t& exp) noexcept -> const char* {
  if (p == last || (*p | 0x20) != 'e') return p;
  const char* s = p + 1;
  bool negative = s != last && *s == '-';
  if (s != last && (*s == '-' || *s == '+')) ++s;
  if (s == last || !is_digit(*s)) return p;
  int64_t value = 0;
  do {
    // Larger exponents saturate: any significand overflows or underflows.
    if (value < 0x10000000) value = value * 10 + (*s - '0');
    ++s;
  } while (s != last && is_digit(*s));
  exp += negative ? -value : value;
  return s;
}

}  // namespace

namespace zmij {
namespace detail {

template <typename Float> auto to_decimal(Float value) noexcept -> dec_fp<> {
  using traits = float_traits<Float>;
  auto bits = traits::to_bits(value);
  auto bin_exp = traits::get_exp(bits);  // binary exponent
  auto bin_sig = traits::get_sig(bits);  // binary significand
  auto negative = traits::is_negative(bits);
  if ZMIJ_UNLIKELY (bin_exp == 0 || bin_exp == traits::exp_mask) {
    if (bin_exp != 0) return {bin_sig, nonfinite_exp, negative};
    if (bin_sig == 0) return {0, 0, negative};
    bin_exp = 1;
    bin_sig |= traits::implicit_bit;
  }
  auto dec = ::to_decimal<Float>(bin_sig ^ traits::implicit_bit, bin_exp,
                                 bin_sig != 0, static_data);
  auto last_digit = -int(dec.has_last_digit) & dec.last_digit;
  return {dec.sig * 10 + uint64_t(last_digit), int(dec.exp), negative};
}

template <typename UInt>
auto write_padded_digits(char* buffer, UInt value) noexcept -> int {
  auto digits = to_digits<sizeof(UInt) * 8>(value, static_data);
  memcpy(buffer, &digits.digits, sizeof(digits.digits));
  return digits.num_digits;
}

template auto write_padded_digits(char*, uint32_t) noexcept -> int;
template auto write_padded_digits(char*, uint64_t) noexcept -> int;

// It is slightly faster to return a pointer to the end than the size.
template <typename Float>
auto write(char* buffer, Float value) noexcept -> char* {
  using traits = float_traits<Float>;
  auto bits = traits::to_bits(value);
  // Keep GCC from moving the value from xmm to a general-purpose register
  // separately for each use.
  if (ZMIJ_X86_64) ZMIJ_ASM(("" : "+r"(bits)));
  auto bin_exp = traits::get_exp(bits);  // binary exponent
  auto bin_sig = traits::get_sig(bits);  // binary significand

  *buffer = '-';
  buffer += traits::is_negative(bits);

  const auto* d = &static_data;
  ZMIJ_ASM(("" : "+r"(d)));  // Load constants from memory.
  uint64_t threshold = traits::num_bits == 64 ? d->threshold : uint64_t(1e7);

  shortest_decimal dec;
  if ZMIJ_UNLIKELY (!traits::is_normal(bin_exp)) {
    if (bin_exp != 0) return write_inf_nan(buffer, bin_sig != 0);
    if (bin_sig == 0) {
      *buffer = '0';
      return buffer + 1;
    }
    dec = ::to_decimal<Float>(bin_sig, 1, true, *d);
    // to_decimal's power of ten comes from the exponent alone, so a subnormal
    // significand comes out short; clz estimates its length within a digit, and
    // dec.sig is 0 for the smallest subnormals, which are all last digit.
    int num_digits = compute_dec_exp(63 - clz(dec.sig | 1)) + (dec.sig != 0);
    num_digits += dec.sig >= pow10s[num_digits];
    int num_zeros = traits::max_digits10 - 3 - num_digits;
    if (num_zeros >= 0) {
      // Padding dec_sig, a digit longer than dec.sig, absorbs the last digit.
      uint64_t dec_sig =
          dec.sig * 10 + uint64_t(-int(dec.has_last_digit) & dec.last_digit);
      dec = {dec_sig * pow10s[num_zeros], dec.exp - num_zeros - 1, 0, false};
    }
  } else {
    dec = ::to_decimal<Float>(bin_sig | traits::implicit_bit, bin_exp,
                              bin_sig != 0, *d);
  }
  bool has_last_digit = dec.has_last_digit;
  bool has_extra_digit = dec.sig >= threshold;
  dec_exp_type dec_exp =
      dec.exp + traits::max_digits10 - 2 + has_extra_digit;
  if ZMIJ_UNLIKELY (traits::num_bits == 32 && dec.sig < uint32_t(1e6)) {
    dec.sig = 10 * dec.sig + uint64_t(-int(has_last_digit) & dec.last_digit);
    has_last_digit = false;
    --dec_exp;
  }

#if ZMIJ_USE_SSE4_1
  if (traits::num_bits == 64 && fixed_layout_table::enable) {
    return write_double_simd(buffer, dec.sig, dec.last_digit, has_last_digit,
                             has_extra_digit, dec_exp, *d);
  }
#endif

  auto dig = to_digits<traits::num_bits>(dec.sig, *d);

  if (traits::num_bits == 32 && float_shuffle_table::enable) {
    return write_float_simd(buffer, dig, dec.last_digit, has_last_digit,
                            has_extra_digit, int(dec_exp), *d);
  }

  // Write significand/fixed.
  char* start = buffer;
  constexpr int bcd_size = traits::num_bits == 64 ? 16 : 8;
  if (dec_exp >= traits::min_fixed_dec_exp &&
      dec_exp <= traits::max_fixed_dec_exp) {
    memcpy(start, &zeros, 8);  // For dec_exp < 0.
    char last_digit = char('0' + (-int(has_last_digit) & dec.last_digit));
    int num_digits = int(select(has_last_digit, bcd_size, dig.num_digits - 1));

    // Materialize the base early so the entry address is `base + idx*32`;
    // otherwise Clang folds the offset in and adds a cycle to the idx chain.
    const auto* fixed_layouts = &d->fixed_layouts;
    if (ZMIJ_AARCH64) ZMIJ_ASM(("" : "+r"(fixed_layouts)));

    fixed_layout_table::entry scratch;
    const auto& layout = fixed_layouts->get(int(dec_exp), scratch);
    buffer += layout.start_pos;
    write_digits(buffer, dig.digits, !has_extra_digit, *d);
    buffer[bcd_size + has_extra_digit - 1] = last_digit;
    unsigned point_pos = layout.point_pos;
    memmove(start + layout.shift_pos, start + point_pos, bcd_size);
    start[point_pos] = '.';
    return buffer + layout.end_pos[num_digits + has_extra_digit - 1];
  }

  buffer += has_extra_digit;
  memcpy(buffer, &dig.digits, bcd_size);
  buffer[bcd_size] = char('0' + dec.last_digit);
  buffer += select(has_last_digit, bcd_size + 1, dig.num_digits);
  start[0] = start[1];
  start[1] = '.';
  buffer -= (buffer - 1 == start + 1);  // Remove trailing point.

  // Write exponent.
  if (exp_string_table::enable) {
    uint64_t exp_data = d->exp_strings.data[dec_exp + exp_string_table::offset];
    int len = int(exp_data >> 56);
    if (is_big_endian) exp_data = byteswap(exp_data);
    memcpy(buffer, &exp_data, traits::max_exponent10 >= 100 ? 8 : 4);
    return buffer + len;
  }
  return write_exp<Float>(buffer, int(dec_exp));
}

template <typename Float>
auto to_decimal_big(Float value) noexcept -> dec_fp<uint128_t> {
  using traits = float_traits<Float>;
  auto bits = traits::to_bits(value);
  auto raw_exp = traits::get_exp(bits);
  auto bin_sig = traits::get_sig(bits);
  bool negative = traits::is_negative(bits);

  if ZMIJ_UNLIKELY (!traits::is_normal(raw_exp)) {
    if (raw_exp != 0) return {bin_sig, nonfinite_exp, negative};
    if (bin_sig == 0) return {0, 0, negative};
    raw_exp = 1;
    bin_sig = bin_sig | traits::implicit_bit;
  }

  // The smallest normal is treated as irregular, but the result is unaffected.
  bool regular = bin_sig != 0;
  bin_sig = bin_sig ^ traits::implicit_bit;
  int bin_exp = int(raw_exp - traits::exp_offset);

  // dec_exp = floor(bin_exp * log10(2) [+ log10(3/4) at a power of two]);
  // scaling by 10**-dec_exp puts the ulp in [1, 10) so the shortest form is the
  // integral part or a neighbor.
  constexpr int64_t log10_2_sig = 20201781;   // round(log10(2) * 2**26)
  constexpr int64_t log10_3_4_sig = 8384497;  // round(-log10(3/4) * 2**26)
  constexpr int64_t log10_2_exp = 26;
  int dec_exp = int((bin_exp * log10_2_sig - (regular ? 0 : log10_3_4_sig)) >>
                    log10_2_exp);

  uint64_t p10_sig[pow10::result_limbs];
  int p10_exp = pow10::compute(-dec_exp, p10_sig);
  // value * 10**-dec_exp = bin_sig * p10_sig / 2**shift
  int shift = -(bin_exp + p10_exp);
  assert(shift >= 128 && shift <= 256);

  // Scale by a power of 10 and split into integral and fractional parts.
  uint64_t sig64[2] = {uint64_t(bin_sig), uint64_t(uint128_t(bin_sig) >> 64)};
  uint64_t product[2 + pow10::result_limbs], scaled[4];
  pow10::mul(sig64, 2, p10_sig, pow10::result_limbs, product);
  pow10::extract(product, 2 + pow10::result_limbs, shift - 128, scaled, 4);
  uint128_t integral = uint128_t(scaled[3]) << 64 | scaled[2];
  uint128_t fractional = uint128_t(scaled[1]) << 64 | scaled[0];
  uint64_t last_digit = uint64_t(integral % 10);

  // half_ulp = floor(p10_sig / 2**(shift-123)): half a binary ulp in c units.
  uint64_t half_ulp64[2];
  pow10::extract(p10_sig, pow10::result_limbs, shift - 123, half_ulp64, 2);
  uint128_t half_ulp = uint128_t(half_ulp64[1]) << 64 | half_ulp64[0];

  // Based on Yaoyuan Guo's (yy) method, adapted to long double.
  uint128_t c = uint128_t(last_digit) << 124 | fractional >> 4;
  uint128_t half = uint128_t(1) << 127;  // fixed point 1/2
  bool even = (uint64_t(bin_sig) & 1) == 0;

  // round_up keeps all digits and rounds the significand to nearest; trim_down
  // drops the last digit; trim_up drops it and carries to the next ten. Exact
  // boundaries are detected by equality and broken toward an even significand.
  bool round_up, trim_down;
  if (regular) {
    round_up = fractional >= half;
    if (fractional == half) round_up = (uint64_t(integral) & 1) != 0;
    trim_down = c <= half_ulp;
    if (c == half_ulp) {
      // 124-bit tie: low 64 bits break it, to even on an exact match.
      uint64_t frac_lo = uint64_t(fractional), ulp_lo;
      pow10::extract(p10_sig, pow10::result_limbs, shift - 127, &ulp_lo, 1);
      trim_down = frac_lo == ulp_lo ? even : frac_lo < ulp_lo;
    }
  } else {
    round_up = fractional > half;
    uint128_t quarter_ulp = half_ulp >> 1;
    if ((fractional >> 4) > quarter_ulp) round_up = true;
    trim_down = c <= quarter_ulp;
  }

  // trim_up iff value + half_ulp reaches the next ten, i.e. c + half_ulp
  // reaches ten; compared as c >= ten - half_ulp so the sum can't overflow
  // 128 bits. A boundary (gap in {0, 1}) breaks to even, guarded by
  // dec_exp == 0 for the exact gap == 0 case.
  uint128_t ten = uint128_t(10) << 124;  // the next ten in c units
  bool trim_up = c >= ten - half_ulp;    // c + half_ulp >= ten
  uint128_t gap = ten - half_ulp - c;    // wraps large if c + half_ulp > ten
  if (gap <= 1 && (dec_exp == 0 || gap == 1)) trim_up = even;

  uint128_t dec_sig = trim_down || trim_up
                          ? integral - last_digit + trim_up * 10
                          : integral + round_up;
  return {dec_sig, dec_exp, negative};
}

template <typename Float>
auto write_big(char* out, size_t n, Float value) noexcept -> size_t {
  using traits = float_traits<Float>;
  dec_fp<uint128_t> dec = to_decimal_big(value);

  writer w = {out, out + n, 0};
  if (dec.negative) w.write('-');
  if (dec.exp == nonfinite_exp)
    return w.write(dec.sig != uint128_t(0) ? "nan" : "inf", 3);
  if (dec.sig == uint128_t(0)) return w.write('0');

  // Convert the significand to digits, msb first, and drop trailing zeros.
  char digits[40];
  char* start = digits + sizeof(digits);
  for (uint128_t x = dec.sig; x != uint128_t(0);)
    *--start = char('0' + divmod10(x));
  int num_digits = int(digits + sizeof(digits) - start);
  int lead_exp = dec.exp + num_digits - 1;
  while (num_digits > 1 && start[num_digits - 1] == '0') --num_digits;

  bool fixed = lead_exp >= traits::min_fixed_dec_exp &&
               lead_exp <= traits::max_fixed_dec_exp;
  return write_number(w, start, num_digits, lead_exp, fixed,
                      num_digits - lead_exp - 1, 0);
}

template <typename Float>
auto write_scientific(char* buffer, Float value, int precision) noexcept
    -> char* {
  assert(precision >= 1 && precision <= 18);
  using traits = float_traits<Float>;
  auto bits = traits::to_bits(value);
  auto bin_exp = traits::get_exp(bits);
  auto bin_sig = traits::get_sig(bits);

  *buffer = '-';
  buffer += traits::is_negative(bits);

  if ZMIJ_UNLIKELY (!traits::is_normal(bin_exp)) {
    if (bin_exp != 0) return write_inf_nan(buffer, bin_sig != 0);
    if (bin_sig == 0) {  // zero, e.g. 0.000e+00
      memset(buffer, '0', size_t(precision + 1));
      buffer[1] = '.';  // Overwritten by the exponent when precision is 1.
      return write_exp<Float>(buffer + precision + (precision > 1), 0);
    }
    normalize<Float>(bin_sig, bin_exp);
  }

  auto dec = ::to_decimal<Float>(bin_sig | traits::implicit_bit,
                                 int(bin_exp - traits::exp_offset), precision);
  auto digits = to_digits<64>(dec.sig / 100, static_data).digits;
  return write_scientific_digits<Float>(buffer, digits, unsigned(dec.sig % 100),
                                        precision, dec.lead_exp);
}

template <typename Float>
auto write_general(char* buffer, Float value, int precision) noexcept -> char* {
  assert(precision >= 1 && precision <= 18);
  using traits = float_traits<Float>;
  auto bits = traits::to_bits(value);
  auto bin_exp = traits::get_exp(bits);
  auto bin_sig = traits::get_sig(bits);

  *buffer = '-';
  buffer += traits::is_negative(bits);

  if ZMIJ_UNLIKELY (!traits::is_normal(bin_exp)) {
    if (bin_exp != 0) return write_inf_nan(buffer, bin_sig != 0);
    if (bin_sig == 0) {  // zero
      *buffer = '0';
      return buffer + 1;
    }
    normalize<Float>(bin_sig, bin_exp);
  }

  auto dec = ::to_decimal<Float>(bin_sig | traits::implicit_bit,
                                 int(bin_exp - traits::exp_offset), precision);

  auto lo = unsigned(dec.sig % 100);
  auto hi = to_digits<64>(dec.sig / 100, static_data);
  int num_digits = lo ? 18 - (lo % 10 == 0) : hi.num_digits;

  int lead_exp = dec.lead_exp;
  // lead_exp < -4 || lead_exp >= precision, as one comparison.
  if (unsigned(lead_exp + 4) >= unsigned(precision + 4)) {
    return write_scientific_digits<Float>(buffer, hi.digits, lo, num_digits,
                                          lead_exp);
  }

  if (lead_exp < 0) {  // fixed with a leading 0.00...: lead_exp in [-4, -1]
    // "0.", then -lead_exp-1 zeros.
    memcpy(buffer, "0.0000", size_t(1 - lead_exp));
    memcpy(buffer + 1 - lead_exp, &hi.digits, 16);
    memcpy(buffer + 17 - lead_exp, digits2(lo), 2);
    return buffer + (1 - lead_exp) + num_digits;
  }

  memcpy(buffer, &hi.digits, 16);
  memcpy(buffer + 16, digits2(lo), 2);
  int point_pos = lead_exp + 1;
  if (point_pos >= num_digits) {  // All significant digits are integral.
    memset(buffer + num_digits, '0', size_t(point_pos - num_digits));
    return buffer + point_pos;
  }
  memmove(buffer + point_pos + 1, buffer + point_pos,
          size_t(num_digits - point_pos));
  buffer[point_pos] = '.';
  return buffer + num_digits + 1;
}

template <typename Float>
auto write_fixed(char* buffer, Float value, int precision) noexcept -> char* {
  assert(precision >= 0 && precision <= 18);
  using traits = float_traits<Float>;
  auto bits = traits::to_bits(value);
  auto bin_exp = traits::get_exp(bits);
  auto bin_sig = traits::get_sig(bits);

  *buffer = '-';
  buffer += traits::is_negative(bits);

  if ZMIJ_UNLIKELY (!traits::is_normal(bin_exp)) {
    if (bin_exp != 0) return write_inf_nan(buffer, bin_sig != 0);
    if (bin_sig == 0) return write_zero(buffer, precision);  // e.g. 0.000
    normalize<Float>(bin_sig, bin_exp);
  }

  bin_exp -= traits::exp_offset;
  bin_sig |= traits::implicit_bit;

  // Scale to 18 significant digits, retaining the fraction for later rounding.
  int dec_exp = compute_dec_exp(int(bin_exp + traits::num_sig_bits)) - 17;
  scaled_value scaled = scale<Float>(bin_sig, int(bin_exp), dec_exp);
  // A one-too-small dec_exp estimate leaves 19 significant digits, so derive
  // the count (and the exact leading exponent) from the truncated integral.
  uint64_t integral = scaled.integral;
  bool has_fraction = (scaled.fraction | scaled.fraction_tail) != 0;
  int num_scaled_digits = 18 + (integral >= pow10s[18]);
  int lead_exp = dec_exp + num_scaled_digits - 1;
  int num_digits = lead_exp + 1 + precision;  // significant digits to emit

  if ZMIJ_UNLIKELY (num_digits <= 0) {
    // |value| < 10**-precision, so it rounds to 0, or up to 10**-precision iff
    // |value| > 0.5 * 10**-precision (a tie rounds to 0). A 19-digit scale has
    // leading digit 1 (< 5), so only the 18-digit case rounds up.
    char* end = write_zero(buffer, precision);
    uint64_t half = 5 * pow10s[17];
    if (num_scaled_digits == 18 && lead_exp == -precision - 1 &&
        (half < integral || (half == integral && has_fraction))) {
      end[-1] = '1';
    }
    return end;
  }

  if ZMIJ_UNLIKELY (num_digits > 18)
    return write_fixed_big(buffer, bin_sig, int(bin_exp), precision);

  uint64_t dec_sig = 0;
  if (num_digits < num_scaled_digits) {
    // Round the dropped decimal digits and retained fraction in one pass.
    uint64_t pow = pow10s[num_scaled_digits - num_digits];
    dec_sig = integral / pow;
    uint64_t remainder = integral - dec_sig * pow;
    uint64_t half = pow / 2;
    // tie_up decides a remainder of exactly half: round up if the fraction
    // below it is nonzero (above the midpoint, not a tie), or on a true tie if
    // dec_sig is odd. For any other remainder it does not change the result.
    uint64_t tie_up = (dec_sig & 1) | has_fraction;
    dec_sig += remainder + tie_up > half;
  } else {
    dec_sig = round_even(scaled);
  }
  if (dec_sig >= pow10s[num_digits]) {  // carry to next power of ten
    ++lead_exp;
    dec_sig /= 10;
  }
  dec_sig *= pow10s[18 - num_digits];
  auto lo = unsigned(dec_sig % 100);
  auto hi = to_digits<64>(dec_sig / 100, static_data);

  int num_int_digits = lead_exp + 1;
  int total = num_int_digits + precision;  // significant digits + zero padding

  if (num_int_digits <= 0) {  // |value| < 1: "0." + leading zeros + digits
    write2(buffer, '0', '.');
    memset(buffer + 2, '0', size_t(-num_int_digits));
    buffer += 2 - num_int_digits;
    memcpy(buffer, &hi.digits, 16);
    memcpy(buffer + 16, digits2(lo), 2);
    return buffer + total;
  }

  memcpy(buffer, &hi.digits, 16);
  memcpy(buffer + 16, digits2(lo), 2);
  buffer[18] = '0';  // at most one carry digit: total <= 18, or 19 on carry
  if (precision == 0) return buffer + total;
  memmove(buffer + num_int_digits + 1, buffer + num_int_digits,
          size_t(precision));
  buffer[num_int_digits] = '.';
  return buffer + total + 1;
}

template <typename Float>
auto write_hex(char* out, size_t n, Float value, int precision,
               bool prefix) noexcept -> size_t {
  using traits = float_traits<Float>;
  auto bits = traits::to_bits(value);
  auto bin_exp = traits::get_exp(bits);
  auto bin_sig = traits::get_sig(bits);

  writer w = {out, out + n, 0};
  if (traits::is_negative(bits)) w.write('-');

  if ZMIJ_UNLIKELY (!traits::is_normal(bin_exp)) {
    if (bin_exp != 0) return w.write(bin_sig != 0 ? "nan" : "inf", 3);
    // Zero has exponent 0 and subnormals the minimum one.
    bin_exp = bin_sig == 0 ? traits::exp_bias : 1;
  } else {
    bin_sig = bin_sig | traits::implicit_bit;
  }
  bin_exp -= traits::exp_bias;

  // Put the leading digit in the top nibble and the fraction below it, so hex
  // digits can be read off the top and a rounding carry reaches the leading
  // digit, e.g. 0x1.f8p+0 rounds to 0x2.0p+0 like glibc's printf.
  constexpr int width = int(sizeof(bin_sig)) * 8;
  bin_sig = bin_sig << (width - 4 - traits::num_sig_bits);

  // Round to `precision` hex digits, ties to even: bias by (half - 1 + lsb)
  // then truncate, where lsb is the low bit of the retained part.
  // Compare digit counts: precision * 4 can overflow for a huge precision.
  if (precision < (traits::num_sig_bits + 3) / 4) {
    int keep = precision * 4;
    int drop = width - 4 - keep;
    auto half = decltype(bin_sig)(1) << (drop - 1);
    auto lsb = (bin_sig >> drop) & 1;
    bin_sig = ((bin_sig + (half - 1 + lsb)) >> drop) << drop;
  }

  if (prefix) w.write("0x", 2);
  w.write("0123456789abcdef"[uint64_t(bin_sig >> (width - 4))]);
  bin_sig = bin_sig << 4;

  if (precision > 0) {
    w.write('.');
    int i = 0;
    do {
      w.write("0123456789abcdef"[uint64_t(bin_sig >> (width - 4))]);
      bin_sig = bin_sig << 4;
      ++i;
    } while (bin_sig != 0);
    w.write_zeros(precision - i);
  }

  char exp[8];
  return w.write(exp, int(write_hex_exp(exp, int(bin_exp)) - exp));
}

template auto to_decimal(float value) noexcept -> dec_fp<>;
template auto to_decimal(double value) noexcept -> dec_fp<>;

template auto write(char* buffer, float value) noexcept -> char*;
template auto write(char* buffer, double value) noexcept -> char*;

template auto write_big(char* out, size_t n, double value, int precision,
                        format fmt) noexcept -> size_t;

template auto write_scientific(char* buffer, float value,
                               int precision) noexcept -> char*;
template auto write_scientific(char* buffer, double value,
                               int precision) noexcept -> char*;

template auto write_general(char* buffer, float value, int precision) noexcept
    -> char*;
template auto write_general(char* buffer, double value, int precision) noexcept
    -> char*;

template auto write_fixed(char* buffer, float value, int precision) noexcept
    -> char*;
template auto write_fixed(char* buffer, double value, int precision) noexcept
    -> char*;

template auto write_hex(char* buffer, double value, bool prefix) noexcept
    -> char*;
template auto write_hex(char* out, size_t n, float value, int precision,
                        bool prefix) noexcept -> size_t;
template auto write_hex(char* out, size_t n, double value, int precision,
                        bool prefix) noexcept -> size_t;

// long double instantiations, only needed when it differs from double; else
// the public wrappers forward long double to the double path.
#if LDBL_MANT_DIG != DBL_MANT_DIG && ZMIJ_USE_LONG_DOUBLE
template auto to_decimal_big(long double value) noexcept -> dec_fp<uint128_t>;
template auto write_big(char* out, size_t n, long double value) noexcept
    -> size_t;
template auto write_big(char* out, size_t n, long double value, int precision,
                        format fmt) noexcept -> size_t;
template auto write_hex(char* buffer, long double value, bool prefix) noexcept
    -> char*;
template auto write_hex(char* out, size_t n, long double value, int precision,
                        bool prefix) noexcept -> size_t;
#endif

}  // namespace detail

auto read(const char* first, const char* last, double& value) noexcept
    -> const char* {
  bool negative = first != last && *first == '-';
  const char* p = first + negative;
  uint64_t dec_sig = 0;
  int short_exp = 0;
  // Find where a number in a buffer ends so it can take the short path.
  const char* end = last - p >= 32 ? find_number_end(p) : last;
  if (!is_big_endian && end && end != p && end - p <= 25 &&
      read_short(p, end, dec_sig, short_exp)) {
    if (short_exp == 0 && dec_sig < (uint64_t(1) << 53)) {
      // Exact, so independent of the rounding mode.
      double d = double(int64_t(dec_sig));
      value = negative ? -d : d;
    } else {
      store_bits(to_bits(dec_sig, short_exp, false), negative, value);
    }
    return end;
  }
  digit_range integer = {p, scan_digits(p, last, dec_sig)};
  p = integer.last;
  digit_range fraction = {p, p};
  if (p != last && *p == '.') {
    fraction.first = ++p;
    p = fraction.last = scan_digits(p, last, dec_sig);
  }
  int64_t num_digits =
      (integer.last - integer.first) + (fraction.last - fraction.first);
  if (num_digits == 0)
    return parse_inf_nan(first, integer.first, last, negative, value);
  int64_t last_exp = fraction.first - fraction.last;
  p = parse_exponent(p, last, last_exp);

  int64_t dec_exp = last_exp;
  bool truncated = false;
  if ZMIJ_UNLIKELY (num_digits > 19) {
    // Take the first 19 significant digits; the rest only scale and round.
    dec_sig = 0;
    int num_taken = 0;
    digit_range ranges[] = {integer, fraction};
    for (digit_range range : ranges) {
      const char* s = range.first;
      if (num_taken == 0) {
        while (s != range.last && *s == '0') ++s;
      }
      for (; s != range.last && num_taken < 19; ++s, ++num_taken)
        dec_sig = dec_sig * 10 + uint64_t(*s - '0');
      dec_exp += range.last - s;
      for (; s != range.last && !truncated; ++s) truncated = *s != '0';
    }
  }

  uint64_t bits = to_bits(dec_sig, dec_exp, truncated);
  if ZMIJ_UNLIKELY ((bits & needs_exact) != 0)
    bits = round_exact(integer, fraction, last_exp, bits & ~needs_exact);
  // to_binary rounds up to infinity at most.
  assert(bits <= inf_bits);
  store_bits(bits, negative, value);
  return p;
}

}  // namespace zmij
