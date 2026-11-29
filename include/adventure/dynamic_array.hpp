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
#include <cstdlib>
#include <cstring>  // for std::memcpy
#include <memory>
#include <type_traits>
#include <utility>

#include "adventure/config.hpp"

namespace adventure::internal {

/// Type tag for exponential growth (growth by a constant factor).
struct ExponentialGrowth {};
/// Type tag for no growth.
struct NoGrowth {};

/// An array that can grow dynamically as elements are added.
/**
 * @tparam T The type of the values stored in the array.
 * @tparam GrowthStrategy The strategy to be applied when the array needs to
 *  grow.
 * @note This dynamic array implementation assumes trivially destructible values
 *  so that clearing or shrinking the array only needs to reset the size without
 *  explicitly calling each elements destructor.
 * @warning This dynamic array implementation does not make a temporary copy of
 *  the argument(s) passed to #push_back or #emplace_back before potentially
 *  growing and is therefore not safe with respect to adding references to
 *  elements within the array itself to the array. If you need to this, make
 *  sure to create a copy of the element to push back beforehand yourself.
 */
template <class T, class GrowthStrategy = ExponentialGrowth>
class DynamicArray {
  static_assert(std::is_trivially_destructible_v<T>,
                "DynamicArray only supports trivially-destructible types");

 public:
  /// The type of the elements stored in the array.
  using value_type = T;
  /// The type used for sizes and indices within this array.
  using size_type = std::size_t;
  /// The type of a reference to an element.
  using reference = T &;
  /// The type of a const reference to an element.
  using const_reference = const T &;
  /// The type of a pointer to an element.
  using pointer = T *;
  /// The type of a const pointer to an element.
  using const_pointer = const T *;

  /// Default constructor.
  constexpr DynamicArray() noexcept = default;

  /// Construct an array with a given initial capacity (NOT size).
  /**
   * @param capacity The initial capacity of this array.
   */
  explicit DynamicArray(std::size_t capacity) { reserve(capacity); }

  /// Deleted copy constructor.
  DynamicArray(const DynamicArray &) = delete;
  /// Deleted copy-assignment.
  DynamicArray &operator=(const DynamicArray &) = delete;

  /// Move-construct an array from another array; invalidates other.
  DynamicArray(DynamicArray &&other) noexcept
      : raw_buf_(std::move(other.raw_buf_)),
        buf_(other.buf_),
        sz_(other.sz_),
        cap_(other.cap_) {
    other.buf_ = nullptr;
    other.sz_ = 0;
    other.cap_ = 0;
  }

  /// Move-assign an array from another array; invalidates other.
  DynamicArray &operator=(DynamicArray &&other) noexcept {
    if (this != &other) {
      raw_buf_ = std::move(other.raw_buf_);
      buf_ = other.buf_;
      sz_ = other.sz_;
      cap_ = other.cap_;

      other.buf_ = nullptr;
      other.sz_ = 0;
      other.cap_ = 0;
    }
    return *this;
  }

  /// Default destructor; memory is freed by unique_ptr.
  ~DynamicArray() noexcept = default;

  /// Get the current size of this array.
  constexpr size_type size() const noexcept { return sz_; }
  /// Get the current capacity of this array.
  constexpr size_type capacity() const noexcept { return cap_; }
  /// Check whether this array is empty or not.
  constexpr bool empty() const noexcept { return sz_ == 0; }

  /// Ensure that at least `n` elements can be stored.
  /**
   * If `n > current capacity` a new buffer is allocated, the old data is copied
   * with a single `memcpy`, and the old buffer is released.
   *
   * @param n The number of elements to reserve space for.
   */
  void reserve(size_type n) {
    if (n <= cap_) return;

    // allocate a new block
    std::size_t bytes = n * sizeof(T);
    void *raw = std::malloc(bytes);
    if (!raw) throw std::bad_alloc();

    T *new_buf = reinterpret_cast<T *>(raw);

    // copy existing data (trivially copyable -> memcpy)
    if (sz_ > 0) {
      std::memcpy(new_buf, buf_, sz_ * sizeof(T));
    }

    // release the old buffer (unique_ptr takes care of it)
    raw_buf_.reset(reinterpret_cast<unsigned char *>(raw));
    buf_ = new_buf;
    cap_ = n;
  }

  /**
   * Ensure that the array can store at least one element beyond its current
   * capacity.
   */
  void ensure_capacity() {
    if constexpr (!std::is_same_v<GrowthStrategy, NoGrowth>) {
      if (sz_ == cap_) [[unlikely]] {
        size_type new_cap = cap_ ? cap_ * 2 : 1;
        reserve(new_cap);
      }
    }
  }

  /// Adds an element to end of the array.
  ADVENTURE_STRONG_INLINE void push_back(const T &v) noexcept {
    ensure_capacity();
    new (&buf_[sz_]) T(v);
    ++sz_;
  }

  /// Adds an element to end of the array; move-constructs the element in place.
  ADVENTURE_STRONG_INLINE void push_back(T &&v) noexcept {
    ensure_capacity();
    new (&buf_[sz_]) T(std::move(v));
    ++sz_;
  }

  /// In-place construct a new element from the given arguments.
  /**
   * @tparam Args The types of the argument to pass to the new element's
   *  constructor.
   * @param args The arguments to pass to the new element's constructor.
   */
  template <class... Args>
  ADVENTURE_STRONG_INLINE T &emplace_back(Args &&...args) noexcept {
    ensure_capacity();
    new (&buf_[sz_]) T(std::forward<Args>(args)...);
    ++sz_;
    return buf_[sz_ - 1];
  }

  /// Clear the array.
  /**
   * Merely resets the array's size, because the elements are trivially
   * destructible.
   */
  void clear() noexcept { sz_ = 0; }

  /// Resize the array.
  /**
   * @param n The new number of elements.
   */
  void resize(size_type n) noexcept {
    if (n > cap_) reserve(n);
    if (n > sz_) {
      for (size_type i = sz_; i < n; ++i) {
        new (&buf_[i]) T();
      }
    }
    // For trivially-destructible types we can just shrink the size.
    sz_ = n;
  }

  /// Get the value of the element at the given index.
  /**
   * @param i The index of the element to access.
   */
  ADVENTURE_STRONG_INLINE reference operator[](size_type i) noexcept {
    assert(i < sz_);
    return buf_[i];
  }

  /// Get a reference to the element at the given index.
  /**
   * @param i The index of the element to access.
   */
  ADVENTURE_STRONG_INLINE const_reference
  operator[](size_type i) const noexcept {
    assert(i < sz_);
    return buf_[i];
  }

  /// Get a pointer to the underlying raw data.
  pointer data() noexcept { return buf_; }
  /// Get a pointer to the underlying raw data; const version.
  const_pointer data() const noexcept { return buf_; }

 private:
  /// The underlying raw storage.
  std::unique_ptr<unsigned char, decltype(&std::free)> raw_buf_{nullptr,
                                                                &std::free};
  /// Pointer to the raw storage reinterpret-casted to the actual type.
  T *buf_ = nullptr;
  /// The current size of the array.
  size_type sz_ = 0;
  /// The current capacity of the array.
  size_type cap_ = 0;
};

}  // namespace adventure::internal
