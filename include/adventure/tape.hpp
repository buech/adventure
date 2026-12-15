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
#include <limits>

#include "adventure/config.hpp"
#include "adventure/dynamic_array.hpp"

namespace adventure {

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
  /// Arities (number of unique expression arguments) per node.
  internal::DynamicArray<std::uint8_t> arities;
  /// Edges per node.
  internal::DynamicArray<Edge<T>> edges;
  /// Adjoint values per node.
  internal::DynamicArray<T> adj;

  /// Get a reference to the global thread-local tape instance.
  static Tape &get_tape() {
    static ADVENTURE_THREAD_LOCAL Tape tape;
    return tape;
  }

  Tape() = default;
  Tape(const Tape &) = delete;
  void operator=(const Tape &) = delete;

  /// Get the current number of nodes.
  std::size_t size() const { return arities.size(); }

  /// Maximum representable index value.
  static constexpr tape_index_t max_index =
      std::numeric_limits<tape_index_t>::max();

  /// Add a node to the tape.
  /**
   * @note This does not add any edges. Any edges that are added before a new
   *  node is created will point to the new node.
   * @param arity The arity (number of inputs/arguments) of the node.
   * @return The tape index of the newly added node.
   */
  ADVENTURE_STRONG_INLINE tape_index_t add_node(std::uint8_t arity) {
    // The index that this node will receive.
    const std::size_t next = arities.size();
    assert(next <= static_cast<std::size_t>(max_index) &&
           "adventure::Tape overflow - index exceeds the maximum value of "
           "ADVENTURE_INDEX_TYPE");

    // Record node metadata.
    arities.push_back(arity);
    adj.push_back(0);

    return static_cast<tape_index_t>(next);
  }

  /// Register an input variable on this tape.
  /**
   * @tparam U The type of the variable to register.
   * @param var The variable to register.
   * @return The tape index of the registered variable.
   */
  template <typename U>
  tape_index_t register_input(U &var) {
    var.idx = add_node(/*arity*/ 0);
    var.tape_ptr = this;
    return var.idx;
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
      var.idx = add_node(/*arity*/ 0);
    else
      var.idx = add_unary(var.idx, T(1));
    var.tape_ptr = this;
    return var.idx;
  }

  /// Reset all adjoints to zero.
  void reset_adj() {
    for (std::size_t i = 0; i < adj.size(); ++i) adj[i] = T(0);
  }

  /// Clear all recorded operations.
  void clear() {
    arities.clear();
    edges.clear();
    adj.clear();
  }

  /// Reserve space for the given number of nodes and edges on the tape.
  /**
   * @param nNodes The number of nodes to reserve space for.
   * @param nEdges The number of edges to reserve space for.
   */
  void reserve(std::size_t nNodes, std::size_t nEdges) {
    arities.reserve(nNodes);
    edges.reserve(nEdges);
    adj.reserve(nNodes);
  }

  /// Evaluate the tape in reverse mode.
  /**
   * Accumulates the partial derivatives of all operations with respect to their
   * inputs into each nodes adjoint storage.
   */
  void backward() {
    const std::size_t node_cnt = arities.size();
    std::size_t edge = edges.size();  // one past last edge

    for (std::size_t i = node_cnt; i-- > 0;) {
      const auto ar = arities[i];
      edge -= ar;  // now points to the first edge of node i

      const T seed = adj[i];
      if (seed == T(0)) [[unlikely]]
        continue;
      // walk the edge block backwards
      for (auto k = ar; k-- > 0;) {
        const auto &e = edges[edge + k];
        adj[e.parent] += e.coeff * seed;
      }
    }
  }

  /// Access the adjoint value stored at the given tape index; const version.
  /**
   * @param idx The tape index at which to access the adjoint value.
   */
  const T &adj_at(tape_index_t idx) const { return adj[idx]; }
  /// Access the adjoint value stored at the given tape index.
  /**
   * @param idx The tape index at which to access the adjoint value.
   */
  T &adj_at(tape_index_t idx) { return adj[idx]; }

 private:
  /// Add a unary node (one parent/incoming edge) to the tape.
  /**
   * @param p The tape index of the parent node.
   * @param c The partial derivative of the unary operation with respect to the
   *  given parent.
   */
  ADVENTURE_STRONG_INLINE tape_index_t add_unary(tape_index_t p, T c) {
    edges.emplace_back(p, c);
    return add_node(/*arity*/ 1);
  }
};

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
  explicit EdgeWriter(Tape<T> &t) : tape(t), start(t.edges.size()) {}

  /// Write an edge defined by a parent index and a coefficient to the tape.
  /**
   * @note The edge is only written to the tape if the coefficient is non-zero
   *  and if the given parent index was not yet written to the tape within the
   *  current range defined by the starting position (`start`) and the number of
   *  edges written so far (`used`). Otherwise, the edge will be merged with the
   *  existing edge by adding their coefficients.
   */
  ADVENTURE_STRONG_INLINE void operator()(tape_index_t parent, T coeff) {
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

/// Get a reference to the global thread-local tape instance.
/**
 * @tparam T The scalar/arithmetic type for which to access the tape instance.
 */
template <typename T>
Tape<T> &get_tape() {
  return Tape<T>::get_tape();
}

}  // namespace adventure
