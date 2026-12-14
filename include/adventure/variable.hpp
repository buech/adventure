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
 * Each Variable holds an index into the thread-local tape. Variables are not
 * automatically added to the tape; they must be explicitly registered as inputs
 * using #adventure::Tape::register_input. Output variables can be registered
 * with #adventure::Tape::register_output, after which their adjoint (gradient)
 * can be set directly via #grad() before calling #adventure::Tape::backward.
 *
 * @tparam T Scalar type (default: double).
 */
template <typename T = double>
class Variable : public ExprBase<Variable<T>, T> {
 public:
  /// The type used to store variables within child expressions.
  using StorageType = Variable<T>;
  /// An invalid index, used by inactive variables.
  static constexpr index_t invalid_idx = static_cast<index_t>(-1);

  /// Default constructor (uninitialized, variable not tracked).
  constexpr ADVENTURE_STRONG_INLINE Variable() noexcept
      : idx(invalid_idx), primal_(T(0)), tape_ptr(nullptr) {}

  /// Construct a variable with a given value.
  /**
   * The variable is *not* automatically added to the tape. Use
   * #adventure::Tape::register_input to add it as a leaf input.
   *
   * @param v Primal value of the variable.
   */
  constexpr ADVENTURE_STRONG_INLINE Variable(T v) noexcept
      : idx(invalid_idx), primal_(v), tape_ptr(nullptr) {}

  /// Copy constructor. Shallow copy of the tape index and primal value.
  /**
   * This is used by expression-template returns so that the resulting Variable
   * refers to the same tape node.
   */
  constexpr ADVENTURE_STRONG_INLINE Variable(const Variable &other) noexcept =
      default;

  /// Move constructor.
  /**
   * Transfers ownership of the tape index and primal value, leaving the source
   * in an invalid state.
   */
  constexpr ADVENTURE_STRONG_INLINE Variable(Variable &&other) noexcept
      : idx(other.idx), primal_(other.primal_), tape_ptr(other.tape_ptr) {
    other.idx = invalid_idx;
    other.primal_ = T(0);
    other.tape_ptr = nullptr;
  }

  constexpr ~Variable() noexcept = default;

  /// Implementation of value access for variables; const version
  constexpr ADVENTURE_STRONG_INLINE const T &value_impl() const noexcept {
    return primal_;
  }

  /// Implementation of value access for variables.
  constexpr ADVENTURE_STRONG_INLINE T &value_impl() noexcept { return primal_; }

  /// Implementation of derivative writing for variables.
  /**
   * The derivative corresponding to this variable is only added to the tape if
   * the variable is active, i.e. if it is the result of an active expression or
   * explicitly registered as active.
   */
  template <class Writer>
  ADVENTURE_STRONG_INLINE void derivative_impl(Writer &&w,
                                               T coeff) const noexcept {
    if (is_active()) {
      w(idx, coeff);
    }
  }

  /// Get a pointer to the tape that this variable is regsitered on.
  constexpr Tape<T> *get_tape_ptr() const { return tape_ptr; }

  /// Access the gradient (adjoint) of this variable.
  /**
   * For tracked variables this returns a reference to the stored adjoint,
   * allowing the user to assign a seed before calling
   * #adventure::Tape::backward.
   *
   * @throws std::logic_error if this variable is not active or not attached to
   *  any tape.
   */
  T &grad() {
    if (!is_active())
      throw std::logic_error(
          "Only gradients of active variables can be accessed!");
    if (!tape_ptr)
      throw std::logic_error("Active variable is not attached to a tape!");
    return tape_ptr->adj_at(idx);
  }

  /// Access the gradient (adjoint) of this variable; const version.
  const T &grad() const {
    if (!is_active())
      throw std::logic_error(
          "Only gradients of active variables can be accessed!");
    if (!tape_ptr)
      throw std::logic_error("Active variable is not attached to a tape!");
    return tape_ptr->adj_at(idx);
  }

  /// Return the tape index of this variable.
  constexpr index_t tape_index() const noexcept { return idx; }

  /// Whether this variable is tracked on a tape.
  constexpr bool is_active() const noexcept { return idx != invalid_idx; }

  /// Copy-assignment.
  /**
   * If ADVENTURE_SHALLOW_COPY is defined, no new tape node will be allocated
   * and the copy will point to the same tape node as the parent. If
   * ADVENTURE_SHALLOW_COPY, a new (unary) node with derivative 1 will be
   * allocated for the copy.
   */
  ADVENTURE_STRONG_INLINE Variable &operator=(const Variable &other) noexcept {
    if (this != &other) {
#ifndef ADVENTURE_SHALLOW_COPY
      primal_ = other.primal_;
      if (other.is_active()) {
        if (idx == other.idx) return *this;
        // Record y = x as a unary node with derivative 1.
        tape_ptr = other.tape_ptr;
        idx = tape_ptr->add_unary(other.idx, T(1));
      } else {
        idx = invalid_idx;
        tape_ptr = nullptr;
      }
#else
      idx = other.idx;
      primal_ = other.primal_;
      tape_ptr = other.tape_ptr;
#endif
    }
    return *this;
  }

  /// Move-assignment.
  /**
   * Transfers ownership of the tape index to the target and leaves the source
   * in a null (invalid) state.
   */
  ADVENTURE_STRONG_INLINE Variable &operator=(Variable &&other) noexcept {
    if (this != &other) {
      idx = other.idx;
      primal_ = other.primal_;
      tape_ptr = other.tape_ptr;
      other.idx = invalid_idx;
      other.primal_ = T(0);
      other.tape_ptr = nullptr;
    }
    return *this;
  }

  /// Assignment from a passive scalar value.
  /**
   * The variable becomes inactive (no tape holds the given value).
   * @param rhs The passive value to construct this variable from.
   */
  ADVENTURE_STRONG_INLINE Variable &operator=(T rhs) noexcept {
    primal_ = rhs;
    idx = invalid_idx;
    tape_ptr = nullptr;
    return *this;
  }

 private:
  /// Index of this Variable on the tape. #invalid_idx if it is inactive.
  index_t idx;
  /// Primal value of this Variable.
  T primal_;
  /// Pointer to the tape that this variable was registered on.
  Tape<T> *tape_ptr;

  /// Construct a Variable from an existing tape index, primal and tape pointer.
  /**
   * @param index The tape index that this variable will be stored at.
   * @param primal The primal value of the constructed variable.
   * @param tape_ptr A pointer to a tape instance that this variable will be
   *  attached to.
   */
  explicit Variable(index_t index, T primal, Tape<T> *tape_ptr)
      : idx(index), primal_(primal), tape_ptr(tape_ptr) {}

  // Grant tape access to private members for registration.
  friend Tape<T>;

  template <class Expr>
  friend Variable<typename Expr::scalar_type> materialise(
      const Expr &e) noexcept;

 public:
  /// Construct a variable from an expression; will evaluate the expression.
  template <class Expr, class = std::enable_if_t<
                            std::is_base_of_v<ExprBase<Expr, T>, Expr>>>
  ADVENTURE_STRONG_INLINE Variable(const Expr &e) : Variable(materialise(e)) {}

  /// Assign a variable from an expression; will evaluate the expression.
  template <class Expr, class = std::enable_if_t<
                            std::is_base_of_v<ExprBase<Expr, T>, Expr>>>
  ADVENTURE_STRONG_INLINE Variable &operator=(const Expr &e) {
    *this = materialise(e);
    return *this;
  }
};

/// Variable is a leaf node with a single parent (itself) when active.
template <class T>
struct parent_count<Variable<T>> : std::integral_constant<std::size_t, 1> {};

/// Functor that writes edges for a derivative chain to a tape.
/**
 * Duplicate edges, i.e. edges from the same input, are merged.
 * @tparam T The arithmetic type representing derivatives on the tape.
 */
template <class T>
struct EdgeWriter {
  /// A reference to the tape to which edges will be written.
  Tape<T> &tape;
  /// The index of the first edge to which derivatives are written contiguously.
  /**
   * Used for merging duplicate edges.
   */
  std::size_t start;
  /// The number of edges written to the tape.
  std::uint8_t used = 0;

  /// Construct a writer from a tape and a starting position.
  explicit EdgeWriter(Tape<T> &t) noexcept : tape(t), start(t.edges.size()) {}

  /// Write an edge defined by a parent index and a coefficient to the tape.
  /**
   * @note The edge is only written to the tape if the coefficient is non-zero
   *  and if the given parent index was not yet written to the tape within the
   *  current range defined by the starting position (`start`) and the number of
   *  edges written so far (`used`). Otherwise, the edge will be merged with the
   *  existing edge by adding their coefficients.
   */
  ADVENTURE_STRONG_INLINE void operator()(typename Tape<T>::index_type parent,
                                          T coeff) noexcept {
    if (coeff == T(0)) return;

    for (std::uint8_t i = 0; i < used; ++i) {
      auto &edge = tape.edges[start + i];
      if (edge.parent == parent) {
        // same parent, just add the coefficient
        edge.coeff += coeff;
        return;
      }
    }

    tape.edges.emplace_back(parent, coeff);
    ++used;
  }
};

/// Get the tape pointer of an #adventure::ConstExpr; always a nullptr.
template <class T>
constexpr Tape<T> *get_tape_ptr(const ConstExpr<T> &) noexcept {
  return nullptr;
}

/// Get the tape pointer of an #adventure::UnaryExpr.
template <class Op, class E, class T>
constexpr Tape<T> *get_tape_ptr(const UnaryExpr<Op, E, T> &e) noexcept {
  return get_tape_ptr(e.first);
}

/// Get the tape pointer of an #adventure::BinExpr.
/**
 * If both sub-expressions' tape pointers are non-nullptr, this asserts that the
 * tape pointers are the same. If one of them is a nullptr, the other one is
 * returned.
 */
template <class Op, class L, class R, class T>
constexpr Tape<T> *get_tape_ptr(const BinExpr<Op, L, R, T> &e) noexcept {
  auto *a = get_tape_ptr(e.first);
  auto *b = get_tape_ptr(e.second);
  assert((!a || !b || a == b) &&
         "Tape pointers of first and second operand of binary expression do "
         "not match.");
  return a ? a : b;
}

/// Get the tape pointer of an #adventure::Variable.
template <class T>
constexpr Tape<T> *get_tape_ptr(const Variable<T> &v) noexcept {
  return v.get_tape_ptr();
}

/// Materialise/evaluate an expression into an #adventure::Variable.
/**
 * This will evaluate the expression to yield its primal value and recursively,
 * depth-first, write the edges corresponding to its partial derivatives to its
 * tape.
 * If the expression has no active parents, a passive variable (not attached to
 * any tape) will be returned.
 *
 * @tparam Expr The type of expression to evaluate.
 * @param e The expression to evaluate
 */
template <class Expr>
ADVENTURE_STRONG_INLINE Variable<typename Expr::scalar_type> materialise(
    const Expr &e) noexcept {
  using T = typename Expr::scalar_type;
  T primal = e.value();

  // How many distinct parents *could* this expression possibly have?
  constexpr std::size_t MAX_PARENTS = parent_count<Expr>::value;

  // pure constant -> no tape node
  if constexpr (MAX_PARENTS == 0) {
    return Variable<T>(primal);
  }

  auto *tape_ptr = get_tape_ptr(e);
  if (!tape_ptr) return Variable<T>(primal);

  EdgeWriter<T> writer(*tape_ptr);
  e.derivative(writer, T(1));

  if (writer.used == 0) {
    return Variable<T>(primal);
  }

  // node metadata, arity = number of distinct parents
  tape_ptr->arities.push_back(writer.used);
  tape_ptr->adj.push_back(0);

  index_t idx = tape_ptr->arities.size() - 1;
  return Variable<T>(idx, primal, tape_ptr);
}

template <class T>
ADVENTURE_STRONG_INLINE auto &operator+=(Variable<T> &lhs, T rhs) {
  lhs = lhs + rhs;
  return lhs;
}

template <class T>
ADVENTURE_STRONG_INLINE auto &operator-=(Variable<T> &lhs, T rhs) {
  lhs = lhs - rhs;
  return lhs;
}

template <class T>
ADVENTURE_STRONG_INLINE auto &operator*=(Variable<T> &lhs, T rhs) {
  lhs = lhs * rhs;
  return lhs;
}

template <class T>
ADVENTURE_STRONG_INLINE auto &operator/=(Variable<T> &lhs, T rhs) {
  lhs = lhs / rhs;
  return lhs;
}

template <class T, class Expr,
          std::enable_if_t<std::is_base_of_v<ExprBase<Expr, T>, Expr>, int> = 0>
ADVENTURE_STRONG_INLINE auto &operator+=(Variable<T> &lhs, const Expr &rhs) {
  lhs = lhs + rhs;
  return lhs;
}

template <class T, class Expr,
          std::enable_if_t<std::is_base_of_v<ExprBase<Expr, T>, Expr>, int> = 0>
ADVENTURE_STRONG_INLINE auto &operator-=(Variable<T> &lhs, const Expr &rhs) {
  lhs = lhs - rhs;
  return lhs;
}

template <class T, class Expr,
          std::enable_if_t<std::is_base_of_v<ExprBase<Expr, T>, Expr>, int> = 0>
ADVENTURE_STRONG_INLINE auto &operator*=(Variable<T> &lhs, const Expr &rhs) {
  lhs = lhs * rhs;
  return lhs;
}

template <class T, class Expr,
          std::enable_if_t<std::is_base_of_v<ExprBase<Expr, T>, Expr>, int> = 0>
ADVENTURE_STRONG_INLINE auto &operator/=(Variable<T> &lhs, const Expr &rhs) {
  lhs = lhs / rhs;
  return lhs;
}

}  // namespace adventure
