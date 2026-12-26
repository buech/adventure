/*
 * Copyright (c) 2026 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#pragma once

#include <array>
#include <cstddef>
#include <type_traits>

#include "adventure/config.hpp"
#include "adventure/expr.hpp"

namespace adventure {

/// Represents a scalar variable participating in forward-mode AD.
/**
 * @tparam T Scalar type (default: double).
 * @tparam N The number of derivative directions (default: 1).
 */
template <typename T = double, std::size_t N = 1>
class Forward : public ExprBase<Forward<T, N>, T> {
 public:
  /// Default constructor.
  constexpr ADVENTURE_STRONG_INLINE Forward() : primal_(T(0)) {}

  /// Construct a variable with a given value.
  /**
   * @param v Primal value of the variable.
   */
  constexpr ADVENTURE_STRONG_INLINE Forward(T v) : primal_(v) {}

  /// Construct a variable from a given value and derivative array.
  /**
   * @param v Primal value of the variable.
   * @param derivatives An initial derivative array.
   */
  constexpr ADVENTURE_STRONG_INLINE Forward(T v,
                                            const std::array<T, N> &derivatives)
      : derivatives_(derivatives), primal_(v) {}

  /// Copy constructor. Copies derivatives and primal value.
  constexpr ADVENTURE_STRONG_INLINE Forward(const Forward &other) = default;

  /// Move constructor.
  /**
   * Transfers ownership of the derivative storage and primal value, leaving the
   * source in an invalid state.
   */
  constexpr ADVENTURE_STRONG_INLINE Forward(Forward &&other)
      : derivatives_(std::move(other.derivatives_)), primal_(other.primal_) {
    other.primal_ = T(0);
  }

  /// Copy-assignment.
  ADVENTURE_STRONG_INLINE Forward &operator=(const Forward &other) = default;

  /// Move-assignment.
  ADVENTURE_STRONG_INLINE Forward &operator=(Forward &&other) {
    if (this != &other) {
      derivatives_ = std::move(other.derivatives_);
      primal_ = other.primal_;
      other.primal_ = T(0);
    }
    return *this;
  }

  /// Default destructor.
  constexpr ~Forward() = default;

  /// Assignment from a passive scalar value; resets all derivatives to zero.
  ADVENTURE_STRONG_INLINE Forward &operator=(T rhs) {
    std::ranges::fill(derivatives_, T(0));
    primal_ = rhs;
    return *this;
  }

  /// Constructs a variable from an expression.
  template <class Expr, class = std::enable_if_t<
                            std::is_base_of_v<ExprBase<Expr, T>, Expr>>>
  ADVENTURE_STRONG_INLINE Forward(const Expr &e) {
    primal_ = e.value();
    // pure constant, derivatives stay zero
    if constexpr (detail::parent_count<Expr>::value == 0) return;
    e.write_derivatives(T(1), derivatives_);
  }

  /// Assign a variable from an expression.
  template <class Expr, class = std::enable_if_t<
                            std::is_base_of_v<ExprBase<Expr, T>, Expr>>>
  ADVENTURE_STRONG_INLINE Forward &operator=(const Expr &e) {
    *this = Forward(e);
    return *this;
  }

  /// Access the derivative storage of this variable.
  auto &grad() { return derivatives_; }
  /// Access the derivative storage of this variable; const version.
  const auto &grad() const { return derivatives_; }

 private:
  /// The derivative storage of this variable; zero-initialized.
  std::array<T, N> derivatives_{};
  /// Primal value of this variable.
  T primal_;

  /// Implementation of value access for variables; const version
  constexpr ADVENTURE_STRONG_INLINE const T &value_impl() const {
    return primal_;
  }
  /// Implementation of value access for variables; const version
  constexpr ADVENTURE_STRONG_INLINE T &value_impl() { return primal_; }

  /// Implementation of derivative writing for tangent variables.
  ADVENTURE_STRONG_INLINE void write_derivatives_impl(
      T coeff, std::array<T, N> &other_derivatives) const {
    if (coeff == T(0)) return;
    for (std::size_t i = 0; i < N; ++i)
      other_derivatives[i] += coeff * derivatives_[i];
  }

  /// Friend declaration, so the CRTP base class has access to implementations.
  friend ExprBase<Forward, T>;
};

template <class T, std::size_t N>
ADVENTURE_STRONG_INLINE Forward<T, N> &operator+=(Forward<T, N> &lhs,
                                                  std::type_identity_t<T> rhs) {
  lhs = lhs + rhs;
  return lhs;
}
template <class T, std::size_t N, class Expr>
ADVENTURE_STRONG_INLINE Forward<T, N> &operator+=(
    Forward<T, N> &lhs, const ExprBase<Expr, T> &rhs) {
  lhs = lhs + rhs;
  return lhs;
}
template <class T, std::size_t N>
ADVENTURE_STRONG_INLINE Forward<T, N> &operator-=(Forward<T, N> &lhs,
                                                  std::type_identity_t<T> rhs) {
  lhs = lhs - rhs;
  return lhs;
}
template <class T, std::size_t N, class Expr>
ADVENTURE_STRONG_INLINE Forward<T, N> &operator-=(
    Forward<T, N> &lhs, const ExprBase<Expr, T> &rhs) {
  lhs = lhs - rhs;
  return lhs;
}
template <class T, std::size_t N>
ADVENTURE_STRONG_INLINE Forward<T, N> &operator*=(Forward<T, N> &lhs,
                                                  std::type_identity_t<T> rhs) {
  lhs = lhs * rhs;
  return lhs;
}
template <class T, std::size_t N, class Expr>
ADVENTURE_STRONG_INLINE Forward<T, N> &operator*=(
    Forward<T, N> &lhs, const ExprBase<Expr, T> &rhs) {
  lhs = lhs * rhs;
  return lhs;
}
template <class T, std::size_t N>
ADVENTURE_STRONG_INLINE Forward<T, N> &operator/=(Forward<T, N> &lhs,
                                                  std::type_identity_t<T> rhs) {
  lhs = lhs / rhs;
  return lhs;
}
template <class T, std::size_t N, class Expr>
ADVENTURE_STRONG_INLINE Forward<T, N> &operator/=(
    Forward<T, N> &lhs, const ExprBase<Expr, T> &rhs) {
  lhs = lhs / rhs;
  return lhs;
}

namespace detail {
/// A tangent variable has a single parent (itself).
template <class T, std::size_t N>
struct parent_count<Forward<T, N>> : std::integral_constant<std::size_t, 1> {};
}  // namespace detail

}  // namespace adventure
