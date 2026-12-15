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
#include <new>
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
 * @note Assumes trivially destructible types. Clearing or shrinking the array
 *  only resets the size without explicitly calling each element's destructor.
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
  constexpr DynamicArray() = default;

  /// Construct an array with a given initial capacity (NOT size).
  /**
   * @param capacity The initial capacity of this array.
   */
  explicit DynamicArray(std::size_t capacity) { allocate(capacity); }

  /// Deleted copy constructor.
  DynamicArray(const DynamicArray &) = delete;
  /// Deleted copy-assignment.
  DynamicArray &operator=(const DynamicArray &) = delete;

  /// Move-construct an array from another array; invalidates other.
  DynamicArray(DynamicArray &&other)
      : raw_buf_(std::exchange(other.raw_buf_, nullptr)),
        buf_(std::exchange(other.buf_, nullptr)),
        sz_(std::exchange(other.sz_, 0)),
        cap_(std::exchange(other.cap_, 0)) {}

  /// Move-assign an array from another array; invalidates other.
  DynamicArray &operator=(DynamicArray &&other) {
    if (this != &other) {
      std::free(raw_buf_);
      raw_buf_ = std::exchange(other.raw_buf_, nullptr);
      buf_ = std::exchange(other.buf_, nullptr);
      sz_ = std::exchange(other.sz_, 0);
      cap_ = std::exchange(other.cap_, 0);
    }
    return *this;
  }

  /// Destructor; frees the underlying raw storage.
  ~DynamicArray() { std::free(raw_buf_); }

  /// Get the current size of this array.
  constexpr size_type size() const { return sz_; }
  /// Get the current capacity of this array.
  constexpr size_type capacity() const { return cap_; }
  /// Check whether this array is empty or not.
  constexpr bool empty() const { return sz_ == 0; }

  /// Ensure that at least `n` elements can be stored.
  /**
   * If `n` is larger than the current capacity, the buffer is re-allocated
   * using std::realloc().
   *
   * @param n The number of elements to reserve space for.
   */
  void reserve(size_type n) {
    if (n > cap_) allocate(n);
  }

  /// Adds an element to end of the array.
  /**
   * @warning Does not create a temporary copy of the argument(s) before
   *  potentially reallocating the underlying buffer. If you want to add
   *  references to elements within the array to the array, create a copy of the
   *  element to add beforehand.
   */
  ADVENTURE_STRONG_INLINE void push_back(const T &v) {
    ensure_capacity();
    new (&buf_[sz_]) T(v);
    ++sz_;
  }

  /// Adds an element to end of the array; move-constructs the element in place.
  /**
   * @warning Does not create a temporary copy of the argument(s) before
   *  potentially reallocating the underlying buffer. If you want to add
   *  references to elements within the array to the array, create a copy of the
   *  element to add beforehand.
   */
  ADVENTURE_STRONG_INLINE void push_back(T &&v) {
    ensure_capacity();
    new (&buf_[sz_]) T(std::move(v));
    ++sz_;
  }

  /// In-place construct a new element from the given arguments.
  /**
   * @warning Does not create a temporary copy of the argument(s) before
   *  potentially reallocating the underlying buffer. If you want to add
   *  references to elements within the array to the array, create a copy of the
   *  element to add beforehand.
   */
  template <class... Args>
  ADVENTURE_STRONG_INLINE T &emplace_back(Args &&...args) {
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
  void clear() { sz_ = 0; }

  /// Resize the array.
  /**
   * @param n The new number of elements.
   */
  void resize(size_type n) {
    if (n > cap_) allocate(n);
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
  ADVENTURE_STRONG_INLINE reference operator[](size_type i) {
    assert(i < sz_);
    return buf_[i];
  }

  /// Get a reference to the element at the given index.
  /**
   * @param i The index of the element to access.
   */
  ADVENTURE_STRONG_INLINE const_reference operator[](size_type i) const {
    assert(i < sz_);
    return buf_[i];
  }

  /// Get a pointer to the underlying raw data.
  pointer data() { return buf_; }
  /// Get a pointer to the underlying raw data; const version.
  const_pointer data() const { return buf_; }

 private:
  /// Allocate a buffer for `n` elements.
  /**
   * The buffer is re-allocated using std::realloc().
   *
   * @param n The number of elements to allocate space for.
   */
  void allocate(size_type n) {
    const std::size_t bytes = n * sizeof(T);
    void *raw = std::realloc(raw_buf_, bytes);
    if (!raw) throw std::bad_alloc();

    raw_buf_ = reinterpret_cast<unsigned char *>(raw);
    buf_ = reinterpret_cast<T *>(raw);
    cap_ = n;
  }

  /// Grow the internal buffer.
  void grow() {
    const size_type new_cap = cap_ ? cap_ * 2 : 1;
    allocate(new_cap);
  }

  /// Ensure that at least one additional element can be stored.
  void ensure_capacity() {
    if constexpr (!std::is_same_v<GrowthStrategy, NoGrowth>) {
      if (sz_ == cap_) [[unlikely]]
        grow();
    }
  }

  /// The underlying raw storage.
  unsigned char *raw_buf_ = nullptr;
  /// Pointer to the raw storage reinterpret-casted to the actual type.
  T *buf_ = nullptr;
  /// The current size of the array.
  size_type sz_ = 0;
  /// The current capacity of the array.
  size_type cap_ = 0;
};

}  // namespace adventure::internal
