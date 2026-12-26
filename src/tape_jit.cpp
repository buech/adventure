/*
 * Copyright (c) 2025-2026 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#include "tape_jit_impl.hpp"

#ifdef ADVENTURE_ENABLE_LLVM_JIT

#include <cassert>
#include <memory>

namespace adventure::jit {

template <typename T>
class TapeJITEngine<T>::Impl : public TapeJITBackend<T> {};

template <typename T>
TapeJITEngine<T>::TapeJITEngine() : impl_(std::make_unique<Impl>()) {}

template <typename T>
TapeJITEngine<T>::~TapeJITEngine() = default;

template <typename T>
TapeJITEngine<T>::TapeJITEngine(TapeJITEngine &&) noexcept = default;

template <typename T>
TapeJITEngine<T> &TapeJITEngine<T>::operator=(TapeJITEngine &&) noexcept =
    default;

template <typename T>
void TapeJITEngine<T>::initialize_llvm() {
  TapeJITBackend<T>::initialize_llvm();
}

template <typename T>
bool TapeJITEngine<T>::is_compiled() const noexcept {
  return impl_ != nullptr && impl_->is_compiled();
}

template <typename T>
void TapeJITEngine<T>::reset() noexcept {
  if (impl_ != nullptr) impl_->reset();
}

template <typename T>
bool TapeJITEngine<T>::compile(const Tape<T> &tape, bool optimize) {
  if (impl_ == nullptr) impl_ = std::make_unique<Impl>();
  return impl_->compile(tape, optimize);
}

template <typename T>
void TapeJITEngine<T>::run_primal(T *primals) const noexcept {
  assert(impl_ != nullptr && impl_->is_compiled());
  impl_->run_primal(primals);
}

template <typename T>
void TapeJITEngine<T>::run_backward(const T *primals, T *adj) const noexcept {
  assert(impl_ != nullptr && impl_->is_compiled());
  impl_->run_backward(primals, adj);
}

template class TapeJITBackend<float>;
template class TapeJITBackend<double>;
template class TapeJITEngine<float>;
template class TapeJITEngine<double>;

}  // namespace adventure::jit

#endif  // ADVENTURE_ENABLE_LLVM_JIT
