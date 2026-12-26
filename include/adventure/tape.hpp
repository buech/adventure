/*
 * Copyright (c) 2025 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>

#include "adventure/config.hpp"
#include "adventure/dynamic_array.hpp"
#include "adventure/expr.hpp"
#include "adventure/ops.hpp"

#ifdef ADVENTURE_ENABLE_LLVM_JIT
#include "adventure/jit/tape_jit.hpp"
#endif

namespace adventure {

// Forward declarations of expression node types.
template <class T>
class Reverse;

/// An edge connecting two nodes in the taped graph.
/**
 * @tparam T The scalar type used to store derivative coefficients.
 */
template <typename T>
struct Edge {
  /// The index of the parent node.
  tape_index_t parent;
  /// The partial derivative of the operation with respect to the parent.
  T coeff;
};

/// The tape that records all operations for a thread.
/**
 * @tparam T Scalar type.
 */
template <typename T>
class Tape {
 public:
  /// An invalid index.
  static constexpr tape_index_t invalid_idx = static_cast<tape_index_t>(-1);

  static Tape &get_tape() {
    static ADVENTURE_THREAD_LOCAL Tape tape;
    return tape;
  }

  Tape() = default;
  Tape(const Tape &) = delete;
  void operator=(const Tape &) = delete;

  /// Get the current number of nodes.
  std::size_t get_num_nodes() const { return primals_.size(); }
  /// Get the current number of edges.
  std::size_t get_num_edges() const { return operands_.size(); }

  /// Maximum representable index value.
  static constexpr tape_index_t max_index =
      std::numeric_limits<tape_index_t>::max();

  /// Register an input variable on this tape.
  /**
   * @tparam U The type of the variable to register.
   * @param var The variable to register.
   * @return The tape index of the registered variable.
   */
  template <typename U>
  tape_index_t register_input(U &var) {
    var.idx_ = add_leaf(var.value());
    var.tape_ptr_ = this;
    return var.idx_;
  }

  /// Register an output variable on this tape.
  /**
   * @tparam U The type of the variable to register.
   * @param var The variable to register.
   * @return The tape index of the registered variable.
   */
  template <typename U>
  tape_index_t register_output(U &var) {
    if (!var.is_active())
      var.idx_ = add_leaf(var.value());
    else
      var.idx_ = add_unary(detail::OpCode::COPY, var.idx_, var.value());
    var.tape_ptr_ = this;
    return var.idx_;
  }

  /// Reset all adjoints to zero.
  void reset_adj() {
    for (std::size_t i = 0; i < adj_.size(); ++i) adj_[i] = T(0);
  }

  /// Clear all recorded operations.
  void clear() noexcept {
    primals_.clear();
    adj_.clear();
    ops_.clear();
    operands_.clear();
#ifdef ADVENTURE_ENABLE_LLVM_JIT
    jit_engine_.reset();
    jit_enabled_ = false;
#endif
  }

  /// Reserve space for the given number of nodes and edges on the tape.
  /**
   * @param nNodes The number of nodes to reserve space for.
   * @param nEdges The number of edges to reserve space for.
   */
  void reserve(std::size_t nNodes, std::size_t nEdges) noexcept {
    primals_.reserve(nNodes);
    adj_.reserve(nNodes);
    ops_.reserve(nNodes);
    operands_.reserve(nEdges);
  }

  void dump() noexcept {
    for (std::size_t i = 0; i < primals_.size(); ++i) {
      std::cout << "prim[" << i << "] = " << primals_[i] << '\n';
      std::cout << " adj[" << i << "] = " << adj_[i] << '\n';
      std::cout << "  op[" << i << "] = " << int(ops_[i]) << '\n';
    }
    std::cout << "------------------" << '\n';
    for (std::size_t i = 0; i < operands_.size(); ++i) {
      std::cout << "operands[" << i << "] = " << operands_[i] << '\n';
    }
    std::cout << "==================" << '\n';
  }

  /// Get the arity (number of inputs) for a given opcode.
  static constexpr std::uint8_t op_arity(detail::OpCode op) noexcept {
    switch (op) {
      case detail::OpCode::CONSTANT:
      case detail::OpCode::LEAF:
        return 0;
      case detail::OpCode::COPY:
      case detail::OpCode::NEG:
      case detail::OpCode::SIN:
      case detail::OpCode::COS:
      case detail::OpCode::EXP:
      case detail::OpCode::LOG:
      case detail::OpCode::LOG10:
      case detail::OpCode::TANH:
      case detail::OpCode::TAN:
      case detail::OpCode::ATAN:
      case detail::OpCode::ABS:
      case detail::OpCode::SQRT:
      case detail::OpCode::QBRT:
        return 1;
      case detail::OpCode::ADD:
      case detail::OpCode::SUB:
      case detail::OpCode::MUL:
      case detail::OpCode::DIV:
      case detail::OpCode::MIN:
      case detail::OpCode::MAX:
      case detail::OpCode::POW:
        return 2;
      case detail::OpCode::CLAMP:
        return 3;
    }
    return 0;
  }

  void compute_primals() noexcept {
    if (primals_.empty()) return;

#ifdef ADVENTURE_ENABLE_LLVM_JIT
    if (jit_enabled_ && jit_engine_.is_compiled()) {
      jit_engine_.run_primal(primals_.data());
      return;
    }
#endif

    std::size_t arg_idx = 0;

    for (std::size_t i = 0; i < ops_.size(); ++i) {
      switch (ops_[i]) {
        case detail::OpCode::CONSTANT:
        case detail::OpCode::LEAF:
          break;

        case detail::OpCode::COPY: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = primals_[p];
          break;
        }
        case detail::OpCode::ADD: {
          tape_index_t lhs = operands_[arg_idx++];
          tape_index_t rhs = operands_[arg_idx++];
          primals_[i] = primals_[lhs] + primals_[rhs];
          break;
        }
        case detail::OpCode::MUL: {
          tape_index_t lhs = operands_[arg_idx++];
          tape_index_t rhs = operands_[arg_idx++];
          primals_[i] = primals_[lhs] * primals_[rhs];
          break;
        }
        case detail::OpCode::SIN: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::sin(primals_[p]);
          break;
        }
        case detail::OpCode::COS: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::cos(primals_[p]);
          break;
        }
        case detail::OpCode::EXP: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::exp(primals_[p]);
          break;
        }
        case detail::OpCode::LOG: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::log(primals_[p]);
          break;
        }
        case detail::OpCode::LOG10: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::log10(primals_[p]);
          break;
        }
        case detail::OpCode::TANH: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::tanh(primals_[p]);
          break;
        }
        case detail::OpCode::TAN: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::tan(primals_[p]);
          break;
        }
        case detail::OpCode::ATAN: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::atan(primals_[p]);
          break;
        }
        case detail::OpCode::ABS: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::abs(primals_[p]);
          break;
        }
        case detail::OpCode::SQRT: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::sqrt(primals_[p]);
          break;
        }
        case detail::OpCode::QBRT: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = std::cbrt(primals_[p]);
          break;
        }
        case detail::OpCode::NEG: {
          tape_index_t p = operands_[arg_idx++];
          primals_[i] = -primals_[p];
          break;
        }
        case detail::OpCode::SUB: {
          tape_index_t lhs = operands_[arg_idx++];
          tape_index_t rhs = operands_[arg_idx++];
          primals_[i] = primals_[lhs] - primals_[rhs];
          break;
        }
        case detail::OpCode::DIV: {
          tape_index_t lhs = operands_[arg_idx++];
          tape_index_t rhs = operands_[arg_idx++];
          primals_[i] = primals_[lhs] / primals_[rhs];
          break;
        }
        case detail::OpCode::MIN: {
          tape_index_t lhs = operands_[arg_idx++];
          tape_index_t rhs = operands_[arg_idx++];
          primals_[i] = std::min(primals_[lhs], primals_[rhs]);
          break;
        }
        case detail::OpCode::MAX: {
          tape_index_t lhs = operands_[arg_idx++];
          tape_index_t rhs = operands_[arg_idx++];
          primals_[i] = std::max(primals_[lhs], primals_[rhs]);
          break;
        }
        case detail::OpCode::POW: {
          tape_index_t lhs = operands_[arg_idx++];
          tape_index_t rhs = operands_[arg_idx++];
          primals_[i] = std::pow(primals_[lhs], primals_[rhs]);
          break;
        }
        case detail::OpCode::CLAMP: {
          tape_index_t first = operands_[arg_idx++];
          tape_index_t second = operands_[arg_idx++];
          tape_index_t third = operands_[arg_idx++];
          primals_[i] =
              std::clamp(primals_[first], primals_[second], primals_[third]);
          break;
        }
      }
    }

    assert(arg_idx == operands_.size() &&
           "Operands buffer was not consumed completely!");
  }

  /// Evaluate the tape in reverse mode.
  /**
   * Accumulates the partial derivatives of all operations with respect to their
   * inputs into each nodes adjoint storage.
   */
  void compute_adjoints() noexcept {
    if (primals_.empty()) return;

#ifdef ADVENTURE_ENABLE_LLVM_JIT
    if (jit_enabled_ && jit_engine_.is_compiled()) {
      jit_engine_.run_backward(primals_.data(), adj_.data());
      return;
    }
#endif

    std::size_t arg_idx = operands_.size();  // points one past the end

    for (std::size_t i = primals_.size(); i-- > 0;) {
      const T seed = adj_[i];
      const detail::OpCode op = ops_[i];

      if (seed == T(0)) {
        // Even if seed == 0, remember to step the cursor past this node's
        // operands!
        arg_idx -= op_arity(op);
        continue;
      }

      switch (op) {
        case detail::OpCode::CONSTANT:
        case detail::OpCode::LEAF:
          break;

        case detail::OpCode::COPY: {
          const tape_index_t p = operands_[--arg_idx];
          adj_[p] += seed;
          break;
        }

        case detail::OpCode::SIN: {
          const tape_index_t p = operands_[--arg_idx];
          adj_[p] += std::cos(primals_[p]) * seed;
          break;
        }

        case detail::OpCode::COS: {
          const tape_index_t p = operands_[--arg_idx];
          adj_[p] -= std::sin(primals_[p]) * seed;
          break;
        }

        case detail::OpCode::EXP: {
          const tape_index_t p = operands_[--arg_idx];
          adj_[p] += std::exp(primals_[p]) * seed;
          break;
        }

        case detail::OpCode::LOG: {
          const tape_index_t p = operands_[--arg_idx];
          adj_[p] += seed / primals_[p];
          break;
        }

        case detail::OpCode::LOG10: {
          const tape_index_t p = operands_[--arg_idx];
          adj_[p] += seed / (primals_[p] * std::log(T(10)));
          break;
        }

        case detail::OpCode::TANH: {
          const tape_index_t p = operands_[--arg_idx];
          const T t = std::tanh(primals_[p]);
          adj_[p] += (T(1) - t * t) * seed;
          break;
        }

        case detail::OpCode::TAN: {
          const tape_index_t p = operands_[--arg_idx];
          const T c = std::cos(primals_[p]);
          adj_[p] += seed / (c * c);
          break;
        }

        case detail::OpCode::ATAN: {
          const tape_index_t p = operands_[--arg_idx];
          adj_[p] += seed / (T(1) + primals_[p] * primals_[p]);
          break;
        }

        case detail::OpCode::ABS: {
          const tape_index_t p = operands_[--arg_idx];
          const T a = primals_[p];
          adj_[p] += (a > T(0) ? T(1) : (a < T(0) ? T(-1) : T(0))) * seed;
          break;
        }

        case detail::OpCode::SQRT: {
          const tape_index_t p = operands_[--arg_idx];
          adj_[p] += (T(0.5) / std::sqrt(primals_[p])) * seed;
          break;
        }

        case detail::OpCode::QBRT: {
          const tape_index_t p = operands_[--arg_idx];
          const T c = std::cbrt(primals_[p]);
          adj_[p] += seed / (T(3) * c * c);
          break;
        }

        case detail::OpCode::NEG: {
          const tape_index_t p = operands_[--arg_idx];
          adj_[p] -= seed;
          break;
        }

        case detail::OpCode::ADD: {
          // Pushed in order (lhs, rhs), so stepping backwards:
          const tape_index_t rhs = operands_[--arg_idx];
          const tape_index_t lhs = operands_[--arg_idx];
          adj_[lhs] += seed;
          adj_[rhs] += seed;
          break;
        }

        case detail::OpCode::SUB: {
          const tape_index_t rhs = operands_[--arg_idx];
          const tape_index_t lhs = operands_[--arg_idx];
          adj_[lhs] += seed;
          adj_[rhs] -= seed;
          break;
        }

        case detail::OpCode::MUL: {
          const tape_index_t rhs = operands_[--arg_idx];
          const tape_index_t lhs = operands_[--arg_idx];
          adj_[lhs] += primals_[rhs] * seed;
          adj_[rhs] += primals_[lhs] * seed;
          break;
        }

        case detail::OpCode::DIV: {
          const tape_index_t rhs = operands_[--arg_idx];
          const tape_index_t lhs = operands_[--arg_idx];
          const T inv_rhs = T(1) / primals_[rhs];
          adj_[lhs] += inv_rhs * seed;
          adj_[rhs] -= (primals_[i] * inv_rhs) * seed;
          break;
        }

        case detail::OpCode::MIN: {
          const tape_index_t rhs = operands_[--arg_idx];
          const tape_index_t lhs = operands_[--arg_idx];
          if (primals_[lhs] < primals_[rhs])
            adj_[lhs] += seed;
          else if (primals_[rhs] < primals_[lhs])
            adj_[rhs] += seed;
          break;
        }

        case detail::OpCode::MAX: {
          const tape_index_t rhs = operands_[--arg_idx];
          const tape_index_t lhs = operands_[--arg_idx];
          if (primals_[lhs] > primals_[rhs])
            adj_[lhs] += seed;
          else if (primals_[rhs] > primals_[lhs])
            adj_[rhs] += seed;
          break;
        }

        case detail::OpCode::CLAMP: {
          const tape_index_t third = operands_[--arg_idx];
          const tape_index_t second = operands_[--arg_idx];
          const tape_index_t first = operands_[--arg_idx];
          adj_[first] +=
              detail::ClampOp::coeff_first(primals_[first], primals_[second],
                                           primals_[third]) *
              seed;
          adj_[second] +=
              detail::ClampOp::coeff_second(primals_[first], primals_[second],
                                            primals_[third]) *
              seed;
          adj_[third] +=
              detail::ClampOp::coeff_third(primals_[first], primals_[second],
                                           primals_[third]) *
              seed;
          break;
        }

        case detail::OpCode::POW: {
          const tape_index_t rhs = operands_[--arg_idx];
          const tape_index_t lhs = operands_[--arg_idx];
          const T a = primals_[lhs];
          const T b = primals_[rhs];
          adj_[lhs] += (b * std::pow(a, b - T(1))) * seed;
          adj_[rhs] += (primals_[i] * std::log(a)) * seed;
          break;
        }
      }
    }

    assert(arg_idx == 0 && "Operands buffer was not consumed completely!");
  }

#ifdef ADVENTURE_ENABLE_LLVM_JIT
  /// Compile the recorded tape using LLVM ORC JIT.
  bool compile_jit(bool optimize = true) {
    bool ok = jit_engine_.compile(*this, optimize);
    jit_enabled_ = ok;
    return ok;
  }

  /// Check whether the tape has a compiled JIT kernel.
  [[nodiscard]] bool is_jit_compiled() const noexcept {
    return jit_engine_.is_compiled();
  }

  /// Enable or disable JIT evaluation (if compiled).
  void set_jit_enabled(bool enabled) noexcept {
    jit_enabled_ = enabled && jit_engine_.is_compiled();
  }
#endif

  /// Access the primal value stored at the given tape index; const version.
  /**
   * @param idx The tape index at which to access the primal value.
   */
  const T &primal_at(tape_index_t idx) const { return primals_[idx]; }
  /// Access the primal value stored at the given tape index.
  /**
   * @param idx The tape index at which to access the primal value.
   */
  T &primal_at(tape_index_t idx) { return primals_[idx]; }
  /// Access the adjoint value stored at the given tape index; const version.
  /**
   * @param idx The tape index at which to access the adjoint value.
   */
  const T &adj_at(tape_index_t idx) const { return adj_[idx]; }
  /// Access the adjoint value stored at the given tape index.
  /**
   * @param idx The tape index at which to access the adjoint value.
   */
  T &adj_at(tape_index_t idx) { return adj_[idx]; }

  /// Returns a const reference to the stored opcodes per node.
  const auto &get_ops() const { return ops_; }
  /// Returns a const reference to the stored operand tape indices.
  const auto &get_operands() const { return operands_; }

  /// Evaluate an expression into tape nodes and edges.
  /**
   * Recursively, depth-first, writes the edges corresponding to partial
   * derivatives to this tape.
   *
   * @tparam Expr The type of expression to process.
   * @param e The expression to process.
   * @return The tape index of the final node corresponding to the expression
   *  result. If the expressions has no active arguments, an invalid index is
   *  returned.
   */
  template <class Expr>
  ADVENTURE_STRONG_INLINE tape_index_t process_expression(const Expr &e) {
    return write_derivatives(e);
  }

 private:
  /// Adds a constant node to the tape.
  /**
   * @param val The constant primal value of the node.
   */
  tape_index_t add_constant(T val) {
    const tape_index_t idx = static_cast<tape_index_t>(primals_.size());
    assert(idx <= static_cast<std::size_t>(max_index) &&
           "adventure::Tape overflow - index exceeds the maximum value of "
           "ADVENTURE_TAPE_INDEX_TYPE");
    primals_.push_back(val);
    adj_.push_back(T(0));
    ops_.push_back(detail::OpCode::CONSTANT);
    return idx;
  }

  /// Adds a leaf node to the tape.
  /**
   * @param primal The primal value of the node.
   */
  tape_index_t add_leaf(T primal) {
    const tape_index_t idx = static_cast<tape_index_t>(primals_.size());
    assert(idx <= static_cast<std::size_t>(max_index) &&
           "adventure::Tape overflow - index exceeds the maximum value of "
           "ADVENTURE_TAPE_INDEX_TYPE");
    primals_.push_back(primal);
    adj_.push_back(T(0));
    ops_.push_back(detail::OpCode::LEAF);
    return idx;
  }

  /// Adds a unary node (a node with one input) to the tape.
  /**
   * @param op A tag for the operation to compute the node's value and
   *  derivative with.
   * @param parent The tape index of the parent (input) node.
   * @param primal The primal value of the node.
   */
  tape_index_t add_unary(detail::OpCode op, tape_index_t parent, T primal) {
    const tape_index_t idx = static_cast<tape_index_t>(primals_.size());
    assert(idx <= static_cast<std::size_t>(max_index) &&
           "adventure::Tape overflow - index exceeds the maximum value of "
           "ADVENTURE_TAPE_INDEX_TYPE");
    primals_.push_back(primal);
    adj_.push_back(T(0));
    ops_.push_back(op);
    operands_.push_back(parent);
    return idx;
  }

  /// Adds a binary node (a node with two inputs) to the tape.
  /**
   * @param op A tag for the operation to compute the node's value and
   *  derivative with.
   * @param left The tape index of the left parent (input) node.
   * @param right The tape index of the right parent (input) node.
   * @param primal The primal value of the node.
   */
  tape_index_t add_binary(detail::OpCode op, tape_index_t left,
                          tape_index_t right, T primal) {
    const tape_index_t idx = static_cast<tape_index_t>(primals_.size());
    assert(idx <= static_cast<std::size_t>(max_index) &&
           "adventure::Tape overflow - index exceeds the maximum value of "
           "ADVENTURE_TAPE_INDEX_TYPE");
    primals_.push_back(primal);
    adj_.push_back(T(0));
    ops_.push_back(op);
    operands_.push_back(left);
    operands_.push_back(right);
    return idx;
  }

  tape_index_t add_ternary(detail::OpCode op, tape_index_t first,
                           tape_index_t second, tape_index_t third, T primal) {
    const tape_index_t idx = static_cast<tape_index_t>(primals_.size());
    assert(idx <= static_cast<std::size_t>(max_index) &&
           "adventure::Tape overflow - index exceeds the maximum value of "
           "ADVENTURE_TAPE_INDEX_TYPE");
    primals_.push_back(primal);
    adj_.push_back(T(0));
    ops_.push_back(op);
    operands_.push_back(first);
    operands_.push_back(second);
    operands_.push_back(third);
    return idx;
  }

  ADVENTURE_STRONG_INLINE tape_index_t
  write_derivatives(const ConstExpr<T> &e) {
    return add_constant(e.value());
  }

  ADVENTURE_STRONG_INLINE tape_index_t
  write_derivatives(const Reverse<T> &var) {
    if (!var.is_active()) return add_leaf(var.value());
    return var.tape_index();
  }

  template <class Op, class E>
  ADVENTURE_STRONG_INLINE tape_index_t
  write_derivatives(const UnaryExpr<Op, E, T> &e) {
    const tape_index_t idx = write_derivatives(e.first);
    return add_unary(Op::opcode, idx, e.value());
  }

  template <class Op, class L, class R>
  ADVENTURE_STRONG_INLINE tape_index_t
  write_derivatives(const BinExpr<Op, L, R, T> &e) {
    const tape_index_t lhs_idx = write_derivatives(e.first);
    const tape_index_t rhs_idx = write_derivatives(e.second);
    return add_binary(Op::opcode, lhs_idx, rhs_idx, e.value());
  }

  template <class Op, class First, class Second, class Third>
  ADVENTURE_STRONG_INLINE tape_index_t
  write_derivatives(const TernaryExpr<Op, First, Second, Third, T> &e) {
    const tape_index_t first_idx = write_derivatives(e.first);
    const tape_index_t second_idx = write_derivatives(e.second);
    const tape_index_t third_idx = write_derivatives(e.third);
    return add_ternary(Op::opcode, first_idx, second_idx, third_idx, e.value());
  }

  /// Primal values per node.
  internal::DynamicArray<T> primals_;
  /// Adjoint values per node.
  internal::DynamicArray<T> adj_;
  /// Operation tags per node.
  internal::DynamicArray<detail::OpCode> ops_;
  /// Tape indices of operands per node.
  internal::DynamicArray<tape_index_t> operands_;

#ifdef ADVENTURE_ENABLE_LLVM_JIT
  /// The JIT engine used to compile the tape.
  jit::TapeJITEngine<T> jit_engine_;
  /// Whether JIT compilation is enabled.
  bool jit_enabled_ = false;

  // Grant JIT engine access to tape storage arrays.
  friend class jit::TapeJITBackend<T>;
#endif
};

/// Get a reference to the global thread-local tape instance.
/**
 * @tparam T The scalar/arithmetic type for which to access the tape instance.
 */
template <typename T>
Tape<T> &get_tape() {
  return Tape<T>::get_tape();
}

}  // namespace adventure
