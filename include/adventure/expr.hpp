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
template <class Op, class First, class Second, class Third, class T>
struct TernaryExpr;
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
  constexpr ADVENTURE_STRONG_INLINE void write_derivatives(
      T coeff, Args &&...args) const {
    static_cast<const Derived &>(*this).write_derivatives_impl(
        coeff, std::forward<Args>(args)...);
  }
};

namespace detail {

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

/// Specialization for #TernaryExpr; sum of all three expressions' parents.
template <class Op, class First, class Second, class Third, class T>
struct parent_count<TernaryExpr<Op, First, Second, Third, T>>
    : std::integral_constant<std::size_t, parent_count<First>::value +
                                              parent_count<Second>::value +
                                              parent_count<Third>::value> {};

/// Specialization for #UnaryExpr.
template <class Op, class E, class T>
struct parent_count<UnaryExpr<Op, E, T>> : parent_count<E> {};

/// Specialization for ConstExpr; always stored by value.
template <class T>
struct expression_storage<ConstExpr<T>> {
  using type = ConstExpr<T>;
};

}  // namespace detail

/// Expression representing an AD constant/passive value.
/**
 * @tparam T The scalar/arithmetic type that this expression represents.
 */
template <class T>
struct ConstExpr : ExprBase<ConstExpr<T>, T> {
  /// The value that this expression represents.
  T result;
  /// Construct a constant expression from a given value.
  constexpr explicit ConstExpr(T v) : result(v) {}

 private:
  /// Implementation of the value access for this expression type.
  constexpr ADVENTURE_STRONG_INLINE T value_impl() const { return result; }
  /// Implementation of derivative writing for this expression type; a no-op.
  template <class... Args>
  constexpr ADVENTURE_STRONG_INLINE void write_derivatives_impl(
      T, Args &&...) const {}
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
  /// The first (left-most) input expression of this binary expression.
  detail::expression_storage_t<First> first;
  /// The second input expression of this binary expression.
  detail::expression_storage_t<Second> second;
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
  BinExpr(First_ &&first, Second_ &&second)
      : first(std::forward<First_>(first)),
        second(std::forward<Second_>(second)),
        result(Op::value(this->first.value(), this->second.value())) {}

 private:
  /// Implementation of the value access for this expression type.
  constexpr ADVENTURE_STRONG_INLINE T value_impl() const { return result; }

  /// Implementation of derivative writing for this expression type.
  /**
   * The expression tree is evaluated depth-first, starting with the first
   * (left-most) input expression.
   */
  template <class... Args>
  constexpr ADVENTURE_STRONG_INLINE void write_derivatives_impl(
      T coeff, Args &&...args) const {
    if constexpr (detail::parent_count<First>::value != 0) {
      const T left_coeff =
          coeff * Op::coeff_left(first.value(), second.value());
      first.write_derivatives(left_coeff, std::forward<Args>(args)...);
    }

    if constexpr (detail::parent_count<Second>::value != 0) {
      const T right_coeff =
          coeff * Op::coeff_right(first.value(), second.value());
      second.write_derivatives(right_coeff, std::forward<Args>(args)...);
    }
  }

  /// Friend declaration, so the CRTP base class has access to implementations.
  friend ExprBase<BinExpr, T>;
};

/// Expression representing an operation with three inputs.
/**
 * @tparam Op The (ternary) operation that this expression represents.
 * @tparam First The type of the first input expression.
 * @tparam Second The type of the second input expression.
 * @tparam Third The type of the third input expression.
 * @tparam T The scalar/arithmetic type that this expression represents.
 */
template <class Op, class First, class Second, class Third, class T>
struct TernaryExpr : ExprBase<TernaryExpr<Op, First, Second, Third, T>, T> {
  /// The first input expression of this ternary expression.
  detail::expression_storage_t<First> first;
  /// The second input expression of this ternary expression.
  detail::expression_storage_t<Second> second;
  /// The third input expression of this ternary expression.
  detail::expression_storage_t<Third> third;
  /// The value/result of this expression.
  T result;

  /// Construct a ternary expression from three parent expressions.
  /**
   * @tparam First_ The type of the first input expression.
   * @tparam Second_ The type of the second input expression.
   * @tparam Third_ The type of the third input expression.
   * @param first The first input expression.
   * @param second The second input expression.
   * @param third The third input expression.
   */
  template <class First_, class Second_, class Third_>
  TernaryExpr(First_ &&first, Second_ &&second, Third_ &&third)
      : first(std::forward<First_>(first)),
        second(std::forward<Second_>(second)),
        third(std::forward<Third_>(third)),
        result(Op::value(this->first.value(), this->second.value(),
                         this->third.value())) {}

 private:
  /// Implementation of the value access for this expression type.
  constexpr ADVENTURE_STRONG_INLINE T value_impl() const { return result; }

  /// Implementation of derivative writing for this expression type.
  /**
   * The expression tree is evaluated depth-first, starting with the first
   * input expression and continuing through the second and third.
   */
  template <class... Args>
  constexpr ADVENTURE_STRONG_INLINE void write_derivatives_impl(
      T coeff, Args &&...args) const {
    if constexpr (detail::parent_count<First>::value != 0) {
      first.write_derivatives(
          coeff * Op::coeff_first(first.value(), second.value(), third.value()),
          std::forward<Args>(args)...);
    }
    if constexpr (detail::parent_count<Second>::value != 0) {
      second.write_derivatives(
          coeff *
              Op::coeff_second(first.value(), second.value(), third.value()),
          std::forward<Args>(args)...);
    }
    if constexpr (detail::parent_count<Third>::value != 0) {
      third.write_derivatives(
          coeff * Op::coeff_third(first.value(), second.value(), third.value()),
          std::forward<Args>(args)...);
    }
  }

  /// Friend declaration, so the CRTP base class has access to implementations.
  friend ExprBase<TernaryExpr, T>;
};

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
  /// The (first and only) input expression of this unary expression.
  detail::expression_storage_t<First> first;
  /// The value/result of this expression.
  T result;

  /// Construct a unary expression from an input expression.
  /**
   * @tparam E_ The type of the input expression of the unary expression.
   * @param e The input expression of the unary expression.
   */
  template <class E_>
  explicit UnaryExpr(E_ &&e)
      : first(std::forward<E_>(e)), result(Op::value(this->first.value())) {}

 private:
  /// Implementation of the value access for this expression type.
  constexpr ADVENTURE_STRONG_INLINE T value_impl() const { return result; }

  /// Implementation of derivative writing for this expression type.
  template <class... Args>
  constexpr ADVENTURE_STRONG_INLINE void write_derivatives_impl(
      T coeff, Args &&...args) const {
    if constexpr (detail::parent_count<First>::value != 0) {
      const T factor = coeff * Op::derivative(first.value());
      first.write_derivatives(factor, std::forward<Args>(args)...);
    }
  }

  /// Friend declaration, so the CRTP base class has access to implementations.
  friend ExprBase<UnaryExpr, T>;
};

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator+(const ExprBase<E, T> &l,
                                                 std::type_identity_t<T> r) {
  return BinExpr<detail::AddOp, E, ConstExpr<T>, T>(static_cast<const E &>(l),
                                                    ConstExpr<T>{r});
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator+(std::type_identity_t<T> l,
                                                 const ExprBase<E, T> &r) {
  return BinExpr<detail::AddOp, ConstExpr<T>, E, T>(ConstExpr<T>{l},
                                                    static_cast<const E &>(r));
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator-(const ExprBase<E, T> &l,
                                                 std::type_identity_t<T> r) {
  return BinExpr<detail::SubOp, E, ConstExpr<T>, T>(static_cast<const E &>(l),
                                                    ConstExpr<T>{r});
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator-(std::type_identity_t<T> l,
                                                 const ExprBase<E, T> &r) {
  return BinExpr<detail::SubOp, ConstExpr<T>, E, T>(ConstExpr<T>{l},
                                                    static_cast<const E &>(r));
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator*(const ExprBase<E, T> &l,
                                                 std::type_identity_t<T> r) {
  return BinExpr<detail::MulOp, E, ConstExpr<T>, T>(static_cast<const E &>(l),
                                                    ConstExpr<T>{r});
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator*(std::type_identity_t<T> l,
                                                 const ExprBase<E, T> &r) {
  return BinExpr<detail::MulOp, ConstExpr<T>, E, T>(ConstExpr<T>{l},
                                                    static_cast<const E &>(r));
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator/(const ExprBase<E, T> &l,
                                                 std::type_identity_t<T> r) {
  return BinExpr<detail::DivOp, E, ConstExpr<T>, T>(static_cast<const E &>(l),
                                                    ConstExpr<T>{r});
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator/(std::type_identity_t<T> l,
                                                 const ExprBase<E, T> &r) {
  return BinExpr<detail::DivOp, ConstExpr<T>, E, T>(ConstExpr<T>{l},
                                                    static_cast<const E &>(r));
}

template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator+(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return BinExpr<detail::AddOp, L, R, T>(static_cast<const L &>(l),
                                         static_cast<const R &>(r));
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator-(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return BinExpr<detail::SubOp, L, R, T>(static_cast<const L &>(l),
                                         static_cast<const R &>(r));
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator*(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return BinExpr<detail::MulOp, L, R, T>(static_cast<const L &>(l),
                                         static_cast<const R &>(r));
}
template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator/(const ExprBase<L, T> &l,
                                                 const ExprBase<R, T> &r) {
  return BinExpr<detail::DivOp, L, R, T>(static_cast<const L &>(l),
                                         static_cast<const R &>(r));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto sin(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::SinOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto cos(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::CosOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto exp(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::ExpOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto log(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::LogOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto log10(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::Log10Op, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto tanh(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::TanhOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto tan(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::TanOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto abs(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::AbsOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto sqrt(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::SqrtOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto cbrt(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::CbrtOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto atan(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::AtanOp, E, T>(static_cast<const E &>(e));
}

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE auto operator-(const ExprBase<E, T> &e) {
  return UnaryExpr<detail::NegOp, E, T>(static_cast<const E &>(e));
}

template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto min(const ExprBase<L, T> &l,
                                           const ExprBase<R, T> &r) {
  return BinExpr<detail::MinOp, L, R, T>(static_cast<const L &>(l),
                                         static_cast<const R &>(r));
}
template <class L, class T>
constexpr ADVENTURE_STRONG_INLINE auto min(const ExprBase<L, T> &l, T r) {
  return min(l, ConstExpr<T>{r});
}
template <class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto min(T l, const ExprBase<R, T> &r) {
  return min(ConstExpr<T>{l}, r);
}

template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto max(const ExprBase<L, T> &l,
                                           const ExprBase<R, T> &r) {
  return BinExpr<detail::MaxOp, L, R, T>(static_cast<const L &>(l),
                                         static_cast<const R &>(r));
}
template <class L, class T>
constexpr ADVENTURE_STRONG_INLINE auto max(const ExprBase<L, T> &l, T r) {
  return max(l, ConstExpr<T>{r});
}
template <class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto max(T l, const ExprBase<R, T> &r) {
  return max(ConstExpr<T>{l}, r);
}

template <class X, class L, class H, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(const ExprBase<X, T> &x,
                                             const ExprBase<L, T> &lo,
                                             const ExprBase<H, T> &hi) {
  return TernaryExpr<detail::ClampOp, X, L, H, T>(static_cast<const X &>(x),
                                                  static_cast<const L &>(lo),
                                                  static_cast<const H &>(hi));
}
template <class X, class L, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(const ExprBase<X, T> &x,
                                             const ExprBase<L, T> &lo, T hi) {
  return clamp(x, lo, ConstExpr<T>{hi});
}
template <class X, class H, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(const ExprBase<X, T> &x, T lo,
                                             const ExprBase<H, T> &hi) {
  return clamp(x, ConstExpr<T>{lo}, hi);
}
template <class X, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(const ExprBase<X, T> &x, T lo,
                                             T hi) {
  return clamp(x, ConstExpr<T>{lo}, ConstExpr<T>{hi});
}
template <class L, class H, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(T x, const ExprBase<L, T> &lo,
                                             const ExprBase<H, T> &hi) {
  return clamp(ConstExpr<T>{x}, lo, hi);
}
template <class L, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(T x, const ExprBase<L, T> &lo,
                                             T hi) {
  return clamp(ConstExpr<T>{x}, lo, ConstExpr<T>{hi});
}
template <class H, class T>
constexpr ADVENTURE_STRONG_INLINE auto clamp(T x, T lo,
                                             const ExprBase<H, T> &hi) {
  return clamp(ConstExpr<T>{x}, ConstExpr<T>{lo}, hi);
}

template <class L, class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto pow(const ExprBase<L, T> &l,
                                           const ExprBase<R, T> &r) {
  return BinExpr<detail::PowOp, L, R, T>(static_cast<const L &>(l),
                                         static_cast<const R &>(r));
}
template <class L, class T>
constexpr ADVENTURE_STRONG_INLINE auto pow(const ExprBase<L, T> &l,
                                           std::type_identity_t<T> r) {
  return pow(l, ConstExpr<T>{r});
}
template <class R, class T>
constexpr ADVENTURE_STRONG_INLINE auto pow(std::type_identity_t<T> l,
                                           const ExprBase<R, T> &r) {
  return pow(ConstExpr<T>{l}, r);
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

template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator==(const ExprBase<E, T> &l,
                                                  std::type_identity_t<T> r) {
  return l.value() == r;
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator==(std::type_identity_t<T> l,
                                                  const ExprBase<E, T> &r) {
  return l == r.value();
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator!=(const ExprBase<E, T> &l,
                                                  std::type_identity_t<T> r) {
  return l.value() != r;
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator!=(std::type_identity_t<T> l,
                                                  const ExprBase<E, T> &r) {
  return l != r.value();
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator<(const ExprBase<E, T> &l,
                                                 std::type_identity_t<T> r) {
  return l.value() < r;
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator<(std::type_identity_t<T> l,
                                                 const ExprBase<E, T> &r) {
  return l < r.value();
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator<=(const ExprBase<E, T> &l,
                                                  std::type_identity_t<T> r) {
  return l.value() <= r;
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator<=(std::type_identity_t<T> l,
                                                  const ExprBase<E, T> &r) {
  return l <= r.value();
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator>(const ExprBase<E, T> &l,
                                                 std::type_identity_t<T> r) {
  return l.value() > r;
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator>(std::type_identity_t<T> l,
                                                 const ExprBase<E, T> &r) {
  return l > r.value();
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator>=(const ExprBase<E, T> &l,
                                                  std::type_identity_t<T> r) {
  return l.value() >= r;
}
template <class E, class T>
constexpr ADVENTURE_STRONG_INLINE bool operator>=(std::type_identity_t<T> l,
                                                  const ExprBase<E, T> &r) {
  return l >= r.value();
}

}  // namespace adventure
