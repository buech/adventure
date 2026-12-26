/*
 * Copyright (c) 2025-2026 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#pragma once

#ifdef ADVENTURE_ENABLE_LLVM_JIT

#include <memory>
#include <type_traits>

namespace adventure {

template <typename T>
class Tape;

namespace jit {

template <typename T>
class TapeJITBackend;

template <typename T>
using PrimalKernel = void (*)(T * /*primals*/);

template <typename T>
using BackwardKernel = void (*)(const T * /*primals*/, T * /*adj*/);

/// JIT compilation and execution engine for Tape operations using LLVM ORC JIT.
template <typename T>
class TapeJITEngine {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "Only float and double are supported for Tape JIT");

 public:
  TapeJITEngine();
  ~TapeJITEngine();

  TapeJITEngine(const TapeJITEngine &) = delete;
  TapeJITEngine &operator=(const TapeJITEngine &) = delete;

  TapeJITEngine(TapeJITEngine &&) noexcept;
  TapeJITEngine &operator=(TapeJITEngine &&) noexcept;

  static void initialize_llvm();
  [[nodiscard]] bool is_compiled() const noexcept;
  void reset() noexcept;
  bool compile(const Tape<T> &tape, bool optimize = true);
  void run_primal(T *primals) const noexcept;
  void run_backward(const T *primals, T *adj) const noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

extern template class TapeJITEngine<float>;
extern template class TapeJITEngine<double>;

}  // namespace jit
}  // namespace adventure

#endif  // ADVENTURE_ENABLE_LLVM_JIT
