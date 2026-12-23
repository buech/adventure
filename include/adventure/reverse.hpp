/*
 * Copyright (c) 2025 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#pragma once

#include <cstddef>
#include <stdexcept>
#include <type_traits>

#include "adventure/config.hpp"
#include "adventure/expr.hpp"
#include "adventure/tape.hpp"

namespace adventure {

/// Represents a scalar variable participating in reverse-mode AD.
/**
 * Each variable holds an index into the thread-local tape. Variables are not
 * automatically added to the tape; they must be explicitly registered as inputs
 * using #adventure::Tape::register_input(). Output variables can be registered
 * with #adventure::Tape::register_output(), after which their adjoint
 * (gradient) can be set directly via #grad() before calling
 * #adventure::Tape::compute_adjoints().
 *
 * @tparam T Scalar type (default: double).
 */
template <typename T = double>
class Reverse : public ExprBase<Reverse<T>, T> {
 public:
  /// An invalid index, used by inactive variables.
  static constexpr tape_index_t invalid_idx = Tape<T>::invalid_idx;

  /// Default constructor (uninitialized, variable not tracked).
  constexpr ADVENTURE_STRONG_INLINE Reverse()
      : idx_(invalid_idx), primal_(T(0)), tape_ptr_(nullptr) {}

  /// Construct a variable with a given value.
  /**
   * The variable is *not* automatically added to the tape. Use
   * #adventure::Tape::register_input() to add it as a leaf input.
   *
   * @param v Primal value of the variable.
   */
  constexpr ADVENTURE_STRONG_INLINE Reverse(T v)
      : idx_(invalid_idx), primal_(v), tape_ptr_(nullptr) {}

  /// Copy constructor. Shallow copy of the tape index and primal value.
  /**
   * This is used by expression-template returns so that the resulting variable
   * refers to the same tape node.
   */
  constexpr ADVENTURE_STRONG_INLINE Reverse(const Reverse &other) = default;

  /// Move constructor.
  /**
   * Transfers ownership of the tape index and primal value, leaving the source
   * in an invalid state.
   */
  constexpr ADVENTURE_STRONG_INLINE Reverse(Reverse &&other)
      : idx_(other.idx_), primal_(other.primal_), tape_ptr_(other.tape_ptr_) {
    other.idx_ = invalid_idx;
    other.primal_ = T(0);
    other.tape_ptr_ = nullptr;
  }

  constexpr ~Reverse() = default;

 private:
  /// Implementation of value access for variables; const version
  constexpr ADVENTURE_STRONG_INLINE const T &value_impl() const {
    return primal_;
  }

  /// Implementation of value access for variables.
  constexpr ADVENTURE_STRONG_INLINE T &value_impl() { return primal_; }

  /// Implementation of derivative writing for variables.
  /**
   * The derivative corresponding to this variable is only added to the tape if
   * the variable is active, i.e. if it is the result of an active expression or
   * explicitly registered as active, and if the edge coefficient is non-zero.
   *
   * @tparam Edges The type of the edge storage to which edges are written.
   * @param edges The edge storage to which edges are written.
   * @param coeff The coefficient/partial derivative of the current edge.
   */
  template <class Edges>
  ADVENTURE_STRONG_INLINE void write_derivatives_impl(T coeff,
                                                      Edges &edges) const {
    if (!is_active() || coeff == T(0)) return;
    edges.emplace_back(idx_, coeff);
  }

  /// Friend declaration, so the CRTP base class has access to implementations.
  friend ExprBase<Reverse, T>;

 public:
  /// Get a pointer to the tape that this variable is regsitered on.
  constexpr Tape<T> *get_tape_ptr() const { return tape_ptr_; }

  /// Access the gradient (adjoint) of this variable.
  /**
   * For tracked variables this returns a reference to the stored adjoint,
   * allowing the user to assign a seed before calling
   * #adventure::Tape::compute_adjoints().
   *
   * @throws std::logic_error if this variable is not active or not attached to
   *  any tape.
   */
  T &grad() {
    if (!is_active())
      throw std::logic_error(
          "Only gradients of active variables can be accessed!");
    if (!tape_ptr_)
      throw std::logic_error("Active variable is not attached to a tape!");
    return tape_ptr_->adj_at(idx_);
  }

  /// Access the gradient (adjoint) of this variable; const version.
  const T &grad() const {
    if (!is_active())
      throw std::logic_error(
          "Only gradients of active variables can be accessed!");
    if (!tape_ptr_)
      throw std::logic_error("Active variable is not attached to a tape!");
    return tape_ptr_->adj_at(idx_);
  }

  /// Return the tape index of this variable.
  constexpr tape_index_t tape_index() const { return idx_; }

  /// Whether this variable is tracked on a tape.
  constexpr bool is_active() const { return idx_ != invalid_idx; }

  /// Copy-assignment.
  /**
   * No new tape node will be allocated, the copy will point to the same tape
   * node as the parent.
   */
  ADVENTURE_STRONG_INLINE Reverse &operator=(const Reverse &other) {
    if (this != &other) {
      idx_ = other.idx_;
      primal_ = other.primal_;
      tape_ptr_ = other.tape_ptr_;
    }
    return *this;
  }

  /// Move-assignment.
  /**
   * Transfers ownership of the tape index to the target and leaves the source
   * in a null (invalid) state.
   */
  ADVENTURE_STRONG_INLINE Reverse &operator=(Reverse &&other) {
    if (this != &other) {
      idx_ = other.idx_;
      primal_ = other.primal_;
      tape_ptr_ = other.tape_ptr_;
      other.idx_ = invalid_idx;
      other.primal_ = T(0);
      other.tape_ptr_ = nullptr;
    }
    return *this;
  }

  /// Assignment from a passive scalar value.
  /**
   * The variable becomes inactive (no tape holds the given value).
   * @param rhs The passive value to construct this variable from.
   */
  ADVENTURE_STRONG_INLINE Reverse &operator=(T rhs) {
    primal_ = rhs;
    idx_ = invalid_idx;
    tape_ptr_ = nullptr;
    return *this;
  }

 private:
  /// Index of this variable on the tape. #invalid_idx if it is inactive.
  tape_index_t idx_;
  /// Primal value of this variable.
  T primal_;
  /// Pointer to the tape that this variable was registered on.
  Tape<T> *tape_ptr_;

  /// Construct a variable from an existing tape index, primal and tape pointer.
  /**
   * @param index The tape index that this variable will be stored at.
   * @param primal The primal value of the constructed variable.
   * @param tape_ptr A pointer to a tape instance that this variable will be
   *  attached to.
   */
  explicit Reverse(tape_index_t index, T primal, Tape<T> *tape_ptr)
      : idx_(index), primal_(primal), tape_ptr_(tape_ptr) {}

  // Grant tape access to private members for registration.
  friend Tape<T>;

  /// Get the tape pointer of an #adventure::ConstExpr; always a nullptr.
  static constexpr Tape<T> *get_tape_ptr(const ConstExpr<T> &) {
    return nullptr;
  }

  /// Get the tape pointer of an #adventure::UnaryExpr.
  template <class Op, class E>
  static constexpr Tape<T> *get_tape_ptr(const UnaryExpr<Op, E, T> &e) {
    return get_tape_ptr(e.first);
  }

  /// Get the tape pointer of an #adventure::BinExpr.
  /**
   * If both sub-expressions' tape pointers are non-nullptr, this asserts that
   * the tape pointers are the same. If one of them is a nullptr, the other one
   * is returned.
   */
  template <class Op, class L, class R>
  static constexpr Tape<T> *get_tape_ptr(const BinExpr<Op, L, R, T> &e) {
    auto *a = get_tape_ptr(e.first);
    auto *b = get_tape_ptr(e.second);
    assert((!a || !b || a == b) &&
           "Tape pointers of first and second operand of binary expression do "
           "not match.");
    return a ? a : b;
  }

  /// Get the tape pointer of an #adventure::TernaryExpr.
  /**
   * If multiple sub-expressions' tape pointers are non-nullptr, this asserts
   * that all pointers are the same. Returns the first non-null pointer, or
   * nullptr if all sub-expressions are passive.
   */
  template <class Op, class First, class Second, class Third>
  static constexpr Tape<T> *get_tape_ptr(
      const TernaryExpr<Op, First, Second, Third, T> &e) {
    auto *a = get_tape_ptr(e.first);
    auto *b = get_tape_ptr(e.second);
    auto *c = get_tape_ptr(e.third);
    assert((!a || !b || a == b) &&
           "Tape pointers of first and second operand of ternary expression "
           "do not match.");
    assert((!a || !c || a == c) &&
           "Tape pointers of first and third operand of ternary expression "
           "do not match.");
    assert((!b || !c || b == c) &&
           "Tape pointers of second and third operand of ternary expression "
           "do not match.");
    return a ? a : (b ? b : c);
  }

  /// Get the tape pointer of an #adventure::Reverse.
  static constexpr Tape<T> *get_tape_ptr(const Reverse<T> &v) {
    return v.get_tape_ptr();
  }

  /// Materialise/evaluate an expression into an #adventure::Reverse.
  /**
   * This will evaluate the expression to yield its primal value and
   * recursively, depth-first, write the edges corresponding to its partial
   * derivatives to its tape. If the expression has no active parents, a passive
   * variable (not attached to any tape) will be returned.
   *
   * @tparam Expr The type of expression to evaluate.
   * @param e The expression to evaluate
   */
  template <class Expr>
  static ADVENTURE_STRONG_INLINE Reverse<T> materialise(const Expr &e) {
    const T primal = e.value();

    // pure constant -> no tape node
    if constexpr (detail::parent_count<Expr>::value == 0) {
      return Reverse<T>(primal);
    }

    auto *tape_ptr = get_tape_ptr(e);
    if (!tape_ptr) return Reverse<T>(primal);

    const tape_index_t idx = tape_ptr->process_expression(e);
    if (idx == invalid_idx) return Reverse<T>(primal);

    return Reverse<T>(idx, primal, tape_ptr);
  }

 public:
  /// Construct a variable from an expression; will evaluate the expression.
  template <class Expr, class = std::enable_if_t<
                            std::is_base_of_v<ExprBase<Expr, T>, Expr>>>
  ADVENTURE_STRONG_INLINE Reverse(const Expr &e) : Reverse(materialise(e)) {}

  /// Assign a variable from an expression; will evaluate the expression.
  template <class Expr, class = std::enable_if_t<
                            std::is_base_of_v<ExprBase<Expr, T>, Expr>>>
  ADVENTURE_STRONG_INLINE Reverse &operator=(const Expr &e) {
    *this = materialise(e);
    return *this;
  }
};

template <class T>
ADVENTURE_STRONG_INLINE Reverse<T> &operator+=(Reverse<T> &lhs,
                                               std::type_identity_t<T> rhs) {
  lhs = lhs + rhs;
  return lhs;
}
template <class T, class Expr>
ADVENTURE_STRONG_INLINE Reverse<T> &operator+=(Reverse<T> &lhs,
                                               const ExprBase<Expr, T> &rhs) {
  lhs = lhs + rhs;
  return lhs;
}
template <class T>
ADVENTURE_STRONG_INLINE Reverse<T> &operator-=(Reverse<T> &lhs,
                                               std::type_identity_t<T> rhs) {
  lhs = lhs - rhs;
  return lhs;
}
template <class T, class Expr>
ADVENTURE_STRONG_INLINE Reverse<T> &operator-=(Reverse<T> &lhs,
                                               const ExprBase<Expr, T> &rhs) {
  lhs = lhs - rhs;
  return lhs;
}
template <class T>
ADVENTURE_STRONG_INLINE Reverse<T> &operator*=(Reverse<T> &lhs,
                                               std::type_identity_t<T> rhs) {
  lhs = lhs * rhs;
  return lhs;
}
template <class T, class Expr>
ADVENTURE_STRONG_INLINE Reverse<T> &operator*=(Reverse<T> &lhs,
                                               const ExprBase<Expr, T> &rhs) {
  lhs = lhs * rhs;
  return lhs;
}
template <class T>
ADVENTURE_STRONG_INLINE Reverse<T> &operator/=(Reverse<T> &lhs,
                                               std::type_identity_t<T> rhs) {
  lhs = lhs / rhs;
  return lhs;
}
template <class T, class Expr>
ADVENTURE_STRONG_INLINE Reverse<T> &operator/=(Reverse<T> &lhs,
                                               const ExprBase<Expr, T> &rhs) {
  lhs = lhs / rhs;
  return lhs;
}

namespace detail {
/// Reverse is a leaf node with a single parent (itself) when active.
template <class T>
struct parent_count<Reverse<T>> : std::integral_constant<std::size_t, 1> {};
}  // namespace detail

}  // namespace adventure
