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
class Tangent : public ExprBase<Tangent<T, N>, T> {
 public:
  /// The type used to store variables within child expressions.
  using StorageType = Tangent<T, N>;

  /// Default constructor.
  constexpr ADVENTURE_STRONG_INLINE Tangent() : primal_(T(0)) {}

  /// Construct a variable with a given value.
  /**
   * @param v Primal value of the variable.
   */
  constexpr ADVENTURE_STRONG_INLINE Tangent(T v) : primal_(v) {}

  /// Construct a variable from a given value and derivative array.
  /**
   * @param v Primal value of the variable.
   * @param derivatives An initial derivative array.
   */
  constexpr ADVENTURE_STRONG_INLINE Tangent(T v,
                                            const std::array<T, N> &derivatives)
      : derivatives_(derivatives), primal_(v) {}

  /// Copy constructor. Copies derivatives and primal value.
  constexpr ADVENTURE_STRONG_INLINE Tangent(const Tangent &other) = default;

  /// Move constructor.
  /**
   * Transfers ownership of the derivative storage and primal value, leaving the
   * source in an invalid state.
   */
  constexpr ADVENTURE_STRONG_INLINE Tangent(Tangent &&other)
      : derivatives_(std::move(other.derivatives_)), primal_(other.primal_) {
    other.primal_ = T(0);
  }

  /// Default destructor.
  constexpr ~Tangent() = default;

  /// Implementation of value access for variables; const version
  constexpr ADVENTURE_STRONG_INLINE const T &value_impl() const {
    return primal_;
  }
  /// Implementation of value access for variables; const version
  constexpr ADVENTURE_STRONG_INLINE T &value_impl() { return primal_; }

  /// Implementation of derivative writing for tangent variables.
  ADVENTURE_STRONG_INLINE void derivative_impl(
      T coeff, std::array<T, N> &other_derivatives) const {
    if (coeff == T(0)) return;
    for (std::size_t i = 0; i < N; ++i)
      other_derivatives[i] += coeff * derivatives_[i];
  }

  /// Access the derivative storage of this variable.
  auto &grad() { return derivatives_; }
  /// Access the derivative storage of this variable; const version.
  const auto &grad() const { return derivatives_; }

  /// Copy-assignment.
  ADVENTURE_STRONG_INLINE Tangent &operator=(const Tangent &other) = default;

  /// Move-assignment.
  ADVENTURE_STRONG_INLINE Tangent &operator=(Tangent &&other) {
    if (this != &other) {
      derivatives_ = std::move(other.derivatives_);
      primal_ = other.primal_;
      other.primal_ = T(0);
    }
    return *this;
  }

  /// Assignment from a passive scalar value; resets all derivatives to zero.
  ADVENTURE_STRONG_INLINE Tangent &operator=(T rhs) {
    std::ranges::fill(derivatives_, T(0));
    primal_ = rhs;
    return *this;
  }

 private:
  /// The derivative storage of this variable; zero-initialized.
  std::array<T, N> derivatives_{};
  /// Primal value of this variable.
  T primal_;

 public:
  /// Constructs a variable from an expression.
  template <class Expr, class = std::enable_if_t<
                            std::is_base_of_v<ExprBase<Expr, T>, Expr>>>
  ADVENTURE_STRONG_INLINE Tangent(const Expr &e) {
    primal_ = e.value();
    // pure constant, derivatives stay zero
    if constexpr (parent_count<Expr>::value == 0) return;
    e.derivative(T(1), derivatives_);
  }

  /// Assign a variable from an expression.
  template <class Expr, class = std::enable_if_t<
                            std::is_base_of_v<ExprBase<Expr, T>, Expr>>>
  ADVENTURE_STRONG_INLINE Tangent &operator=(const Expr &e) {
    *this = Tangent(e);
    return *this;
  }
};

/// A tangent variable has a single parent (itself).
template <class T, std::size_t N>
struct parent_count<Tangent<T, N>> : std::integral_constant<std::size_t, 1> {};

template <class T, std::size_t N>
ADVENTURE_STRONG_INLINE auto &operator+=(Tangent<T, N> &lhs, T rhs) {
  lhs = lhs + rhs;
  return lhs;
}

template <class T, std::size_t N>
ADVENTURE_STRONG_INLINE auto &operator-=(Tangent<T, N> &lhs, T rhs) {
  lhs = lhs - rhs;
  return lhs;
}

template <class T, std::size_t N>
ADVENTURE_STRONG_INLINE auto &operator*=(Tangent<T, N> &lhs, T rhs) {
  lhs = lhs * rhs;
  return lhs;
}

template <class T, std::size_t N>
ADVENTURE_STRONG_INLINE auto &operator/=(Tangent<T, N> &lhs, T rhs) {
  lhs = lhs / rhs;
  return lhs;
}

template <class T, std::size_t N, class Expr,
          std::enable_if_t<std::is_base_of_v<ExprBase<Expr, T>, Expr>, int> = 0>
ADVENTURE_STRONG_INLINE auto &operator+=(Tangent<T, N> &lhs, const Expr &rhs) {
  lhs = lhs + rhs;
  return lhs;
}

template <class T, std::size_t N, class Expr,
          std::enable_if_t<std::is_base_of_v<ExprBase<Expr, T>, Expr>, int> = 0>
ADVENTURE_STRONG_INLINE auto &operator-=(Tangent<T, N> &lhs, const Expr &rhs) {
  lhs = lhs - rhs;
  return lhs;
}

template <class T, std::size_t N, class Expr,
          std::enable_if_t<std::is_base_of_v<ExprBase<Expr, T>, Expr>, int> = 0>
ADVENTURE_STRONG_INLINE auto &operator*=(Tangent<T, N> &lhs, const Expr &rhs) {
  lhs = lhs * rhs;
  return lhs;
}

template <class T, std::size_t N, class Expr,
          std::enable_if_t<std::is_base_of_v<ExprBase<Expr, T>, Expr>, int> = 0>
ADVENTURE_STRONG_INLINE auto &operator/=(Tangent<T, N> &lhs, const Expr &rhs) {
  lhs = lhs / rhs;
  return lhs;
}

}  // namespace adventure
