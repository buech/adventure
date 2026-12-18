/*
 * Copyright (c) 2025 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#pragma once

#include <type_traits>
#include <utility>

#include "adventure/config.hpp"
#include "adventure/ops.hpp"

namespace adventure {

// Forward declarations of expression node types.
template <class T>
struct ConstExpr;
template <class Op, class L, class R, class T>
struct BinExpr;
template <class Op, class E, class T>
struct UnaryExpr;

/// Base class for all expression types (via CRTP).
/**
 * @tparam Derived The type of the derived class.
 * @tparam T The scalar (arithmetic) type this expression represents.
 */
template <class Derived, class T>
struct ExprBase {
  /// The scalar (arithmetic) type this expression represents.
  using scalar_type = T;
  /// Access the value that this expression represents; const version.
  /**
   * @note May return by value or reference, depending on the derived class.
   */
  constexpr ADVENTURE_STRONG_INLINE decltype(auto) value() const {
    return static_cast<const Derived &>(*this).value_impl();
  }
  /// Access the value that this expression represents.
  /**
   * @note May return by value or reference, depending on the derived class.
   */
  constexpr ADVENTURE_STRONG_INLINE decltype(auto) value() {
    return static_cast<Derived &>(*this).value_impl();
  }
  /// Write derivative information using the given writer (functor).
  /**
   * @tparam Args Types of additional arguments to forward to the
   *  implementation.
   * @param coeff A coefficient to scale this expression's coefficient with.
   * @param args Additional arguments to forward to the implementation.
   */
  template <class... Args>
  constexpr ADVENTURE_STRONG_INLINE void derivative(T coeff,
                                                    Args &&...args) const {
    static_cast<const Derived &>(*this).derivative_impl(
        coeff, std::forward<Args>(args)...);
  }
  /// Whether the lhs expression's value is equal to a scalar value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator==(const ExprBase &l,
                                                           T r) {
    return l.value() == r;
  }
  /// Whether the lhs expression's value is not equal to a scalar value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator!=(const ExprBase &l,
                                                           T r) {
    return l.value() != r;
  }
  /// Whether the lhs expression's value is smaller than a scalar value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator<(const ExprBase &l,
                                                          T r) {
    return l.value() < r;
  }
  /// Whether the lhs expression's value is smaller or equal to a scalar value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator<=(const ExprBase &l,
                                                           T r) {
    return l.value() <= r;
  }
  /// Whether the lhs expression's value is larger than a scalar value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator>(const ExprBase &l,
                                                          T r) {
    return l.value() > r;
  }
  /// Whether the lhs expression's value is larger or equal to a scalar value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator>=(const ExprBase &l,
                                                           T r) {
    return l.value() >= r;
  }
  /// Whether a scalar value is equal to rhs expression's value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator==(T l,
                                                           const ExprBase &r) {
    return l == r.value();
  }
  /// Whether a scalar value is not equal to rhs expression's value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator!=(T l,
                                                           const ExprBase &r) {
    return l != r.value();
  }
  /// Whether a scalar value is smaller than rhs expression's value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator<(T l,
                                                          const ExprBase &r) {
    return l < r.value();
  }
  /// Whether a scalar value is smaller or equal to rhs expression's value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator<=(T l,
                                                           const ExprBase &r) {
    return l <= r.value();
  }
  /// Whether a scalar value is larger than rhs expression's value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator>(T l,
                                                          const ExprBase &r) {
    return l > r.value();
  }
  /// Whether a scalar value is larger or equal to rhs expression's value.
  constexpr friend ADVENTURE_STRONG_INLINE bool operator>=(T l,
                                                           const ExprBase &r) {
    return l >= r.value();
  }
};

/// Type trait giving the number of parent nodes of an expression.
/**
 * @tparam E The expression whose number of parents to check.
 */
template <class E>
struct parent_count;  // primary template (undefined)

/// Specialization for #ConstExpr; always 0.
template <class T>
struct parent_count<ConstExpr<T>> : std::integral_constant<std::size_t, 0> {};

/// Specialization for #BinExpr; sum of both expression's number of parents.
template <class Op, class L, class R, class T>
struct parent_count<BinExpr<Op, L, R, T>>
    : std::integral_constant<std::size_t, parent_count<L>::value +
                                              parent_count<R>::value> {};

/// Specialization for #UnaryExpr.
template <class Op, class E, class T>
struct parent_count<UnaryExpr<Op, E, T>> : parent_count<E> {};

/// Expression representing an AD constant/passive value.
/**
 * @tparam T The scalar/arithmetic type that this expression represents.
 */
template <class T>
struct ConstExpr : ExprBase<ConstExpr<T>, T> {
  /// The type used to store this expression within child expressions.
  using StorageType = ConstExpr<T>;
  /// The value that this expression represents.
  T result;
  /// Construct a constant expression from a given value.
  constexpr explicit ConstExpr(T v) : result(v) {}

 private:
  /// Implementation of the value access for this expression type.
  constexpr ADVENTURE_STRONG_INLINE T value_impl() const { return result; }
  /// Implementation of derivative writing for this expression type; a no-op.
  template <class... Args>
  constexpr ADVENTURE_STRONG_INLINE void derivative_impl(T, Args &&...) const {}
  /// Friend declaration, so the CRTP base class has access to implementations.
  friend ExprBase<ConstExpr, T>;
};

/// Expression representing an operation with two inputs.
/**
 * @tparam Op The (binary) operation that this expression represents, e.g.
 *  addition, subtraction, multiplication, etc.
 * @tparam First The type of the first (left-most) input expression of the
 *  binary expression.
 * @tparam Second The type of the second input expression of the binary
 *  expression.
 * @tparam T The scalar/arithmetic type that this expression represents.
 */
template <class Op, class First, class Second, class T>
struct BinExpr : ExprBase<BinExpr<Op, First, Second, T>, T> {
  /// The type used to store this expression within child expressions.
  using StorageType = BinExpr<Op, First, Second, T>;
  /// The first (left-most) input expression of this binary expression.
  typename First::StorageType first;
  /// The second input expression of this binary expression.
  typename Second::StorageType second;
  /// The value/result of this expression.
  T result;

  /// Construct a binary expression from two parent expressions.
  /**
   * @tparam First_ The type of the first (left-most) input expression of the
   *  binary expression.
   * @tparam Second_ The type of the second input expression of the binary
   *  expression.
   * @param first A reference to the first (left-most) input expression of the
   *  binary expression.
   * @param second A reference to the second input expression of the binary
   *  expression.
   */
  template <class First_, class Second_>
  BinExpr(First_ &first, Second_ &second)
      : first(first),
        second(second),
        result(Op::value(first.value(), second.value())) {}

 private:
  /// Implementation of the value access for this expression type.
  constexpr ADVENTURE_STRONG_INLINE T value_impl() const { return result; }

  /// Implementation of derivative writing for this expression type.
  /**
   * The expression tree is evaluated depth-first, starting with the first
   * (left-most) input expression.
   */
  template <class... Args>
  constexpr ADVENTURE_STRONG_INLINE void derivative_impl(T coeff,
                                                         Args &&...args) const {
    if constexpr (parent_count<First>::value != 0) {
      const T left_coeff =
          coeff * Op::coeff_left(first.value(), second.value());
      first.derivative(left_coeff, std::forward<Args>(args)...);
    }

    if constexpr (parent_count<Second>::value != 0) {
      const T right_coeff =
          coeff * Op::coeff_right(first.value(), second.value());
      second.derivative(right_coeff, std::forward<Args>(args)...);
    }
  }

  /// Friend declaration, so the CRTP base class has access to implementations.
  friend ExprBase<BinExpr, T>;
};

/// Lifts scalars into the expression system.
template <class T>
constexpr ADVENTURE_STRONG_INLINE auto as_expr(T v) {
  return ConstExpr<T>(v);
}

/// Expression representing an operation with one input.
/**
 * @tparam Op The unary operation that this expression represents, e.g. sin,
 *  cos, log, etc.
 * @tparam First The type of the (first and only) input expression of the unary
 *  expression.
 * @tparam T The scalar/arithmetic type that this expression represents.
 */
template <class Op, class First, class T>
struct UnaryExpr : ExprBase<UnaryExpr<Op, First, T>, T> {
  /// The type used to store this expression within child expressions.
  using StorageType = UnaryExpr<Op, First, T>;
  /// The (first and only) input expression of this unary expression.
  typename First::StorageType first;
  /// The value/result of this expression.
  T result;

  /// Construct a unary expression from an input expression.
  /**
   * @tparam E_ The type of the input expression of the unary expression.
   * @param e The input expression of the unary expression.
   */
  template <class E_>
  explicit UnaryExpr(E_ &e) : first(e), result(Op::value(first.value())) {}

 private:
  /// Implementation of the value access for this expression type.
  constexpr ADVENTURE_STRONG_INLINE T value_impl() const { return result; }

  /// Implementation of derivative writing for this expression type.
  template <class... Args>
  constexpr ADVENTURE_STRONG_INLINE void derivative_impl(T coeff,
                                                         Args &&...args) const {
    if constexpr (parent_count<First>::value != 0) {
      const T factor = coeff * Op::derivative(first.value());
      first.derivative(factor, std::forward<Args>(args)...);
    }
  }

  /// Friend declaration, so the CRTP base class has access to implementations.
  friend ExprBase<UnaryExpr, T>;
};

template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator+(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return BinExpr<AddOp, L, R, T>(static_cast<const L &>(l),
                                 static_cast<const R &>(r));
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator-(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return BinExpr<SubOp, L, R, T>(static_cast<const L &>(l),
                                 static_cast<const R &>(r));
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator*(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return BinExpr<MulOp, L, R, T>(static_cast<const L &>(l),
                                 static_cast<const R &>(r));
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator/(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return BinExpr<DivOp, L, R, T>(static_cast<const L &>(l),
                                 static_cast<const R &>(r));
}

template <class L, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto operator/(const ExprBase<L, T> &l, U r) {
  return l / ConstExpr<T>{static_cast<T>(r)};
}
template <class R, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto operator/(U l, const ExprBase<R, T> &r) {
  return ConstExpr<T>{static_cast<T>(l)} / r;
}

template <class L, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto operator*(const ExprBase<L, T> &l, U r) {
  return l * ConstExpr<T>{static_cast<T>(r)};
}
template <class R, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto operator*(U l, const ExprBase<R, T> &r) {
  return ConstExpr<T>{static_cast<T>(l)} * r;
}

template <class L, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto operator+(const ExprBase<L, T> &l, U r) {
  return l + ConstExpr<T>{static_cast<T>(r)};
}
template <class R, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto operator+(U l, const ExprBase<R, T> &r) {
  return ConstExpr<T>{static_cast<T>(l)} + r;
}

template <class L, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto operator-(const ExprBase<L, T> &l, U r) {
  return l - ConstExpr<T>{static_cast<T>(r)};
}
template <class R, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto operator-(U l, const ExprBase<R, T> &r) {
  return ConstExpr<T>{static_cast<T>(l)} - r;
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto sin(const ExprBase<E, T> &e) {
  return UnaryExpr<SinOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto cos(const ExprBase<E, T> &e) {
  return UnaryExpr<CosOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto exp(const ExprBase<E, T> &e) {
  return UnaryExpr<ExpOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto log(const ExprBase<E, T> &e) {
  return UnaryExpr<LogOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto log10(const ExprBase<E, T> &e) {
  return UnaryExpr<Log10Op, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto tanh(const ExprBase<E, T> &e) {
  return UnaryExpr<TanhOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto tan(const ExprBase<E, T> &e) {
  return UnaryExpr<TanOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto abs(const ExprBase<E, T> &e) {
  return UnaryExpr<AbsOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto sqrt(const ExprBase<E, T> &e) {
  return UnaryExpr<SqrtOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto cbrt(const ExprBase<E, T> &e) {
  return UnaryExpr<CbrtOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto atan(const ExprBase<E, T> &e) {
  return UnaryExpr<AtanOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator-(const ExprBase<E, T> &e) {
  return UnaryExpr<NegOp, E, T>(static_cast<const E &>(e));
}

template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto min(const ExprBase<L, T> &l,
                                           const ExprBase<R, T> &r) {
  return BinExpr<MinOp, L, R, T>(static_cast<const L &>(l),
                                 static_cast<const R &>(r));
}
template <class L, class T>
constexpr ADVENTURE_STRONG_INLINE auto min(const ExprBase<L, T> &l, T r) {
  return min(l, as_expr(r));
}
template <class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto min(T l, const ExprBase<R, T> &r) {
  return min(as_expr(l), r);
}

template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto max(const ExprBase<L, T> &l,
                                           const ExprBase<R, T> &r) {
  return BinExpr<MaxOp, L, R, T>(static_cast<const L &>(l),
                                 static_cast<const R &>(r));
}
template <class L, class T>
constexpr ADVENTURE_STRONG_INLINE auto max(const ExprBase<L, T> &l, T r) {
  return max(l, as_expr(r));
}
template <class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto max(T l, const ExprBase<R, T> &r) {
  return max(as_expr(l), r);
}

template <class X, class L, class H, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(const ExprBase<X, T> &x,
                                             const ExprBase<L, T> &lo,
                                             const ExprBase<H, T> &hi) {
  return max(min(x, hi), lo);
}
template <class X, class L, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(const ExprBase<X, T> &x,
                                             const ExprBase<L, T> &lo, T hi) {
  return clamp(x, lo, as_expr(hi));
}
template <class X, class H, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(const ExprBase<X, T> &x, T lo,
                                             const ExprBase<H, T> &hi) {
  return clamp(x, as_expr(lo), hi);
}
template <class X, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(const ExprBase<X, T> &x, T lo,
                                             T hi) {
  return clamp(x, as_expr(lo), as_expr(hi));
}
template <class L, class H, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(T x, const ExprBase<L, T> &lo,
                                             const ExprBase<H, T> &hi) {
  return clamp(as_expr(x), lo, hi);
}
template <class L, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(T x, const ExprBase<L, T> &lo,
                                             T hi) {
  return clamp(as_expr(x), lo, as_expr(hi));
}
template <class H, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(T x, T lo,
                                             const ExprBase<H, T> &hi) {
  return clamp(as_expr(x), as_expr(lo), hi);
}

template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto pow(const ExprBase<L, T> &l,
                                           const ExprBase<R, T> &r) {
  return BinExpr<PowOp, L, R, T>(static_cast<const L &>(l),
                                 static_cast<const R &>(r));
}
template <class L, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto pow(const ExprBase<L, T> &l, U r) {
  return pow(l, ConstExpr<T>{static_cast<T>(r)});
}
template <class R, class T, class U,
          std::enable_if_t<std::is_convertible_v<U, T>, int> = 0>
constexpr ADVENTURE_STRONG_INLINE auto pow(U l, const ExprBase<R, T> &r) {
  return pow(ConstExpr<T>{static_cast<T>(l)}, r);
}

template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator==(const ExprBase<L, T> &l,
                                                  const ExprBase<R, T> &r) {
  return l.value() == r.value();
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator!=(const ExprBase<L, T> &l,
                                                  const ExprBase<R, T> &r) {
  return l.value() != r.value();
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator<(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return l.value() < r.value();
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator<=(const ExprBase<L, T> &l,
                                                  const ExprBase<R, T> &r) {
  return l.value() <= r.value();
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator>(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return l.value() > r.value();
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator>=(const ExprBase<L, T> &l,
                                                  const ExprBase<R, T> &r) {
  return l.value() >= r.value();
}

}  // namespace adventure
