/*
 * Copyright (c) 2025 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#pragma once

#include <cstdint>
#include <type_traits>

#define ADVENTURE_VERSION_MAJOR 1
#define ADVENTURE_VERSION_MINOR 0
#define ADVENTURE_VERSION_PATCH 0

/// The type used for indexing into tapes.
#ifndef ADVENTURE_TAPE_INDEX_TYPE
#define ADVENTURE_TAPE_INDEX_TYPE std::uint32_t
#endif

/// Turn on/off forced inlining.
#ifndef ADVENTURE_ENABLE_STRONG_INLINE
#define ADVENTURE_ENABLE_STRONG_INLINE 1
#endif

/// Alias for the `inline` keyword, plus potential attributes.
#ifndef ADVENTURE_STRONG_INLINE
#if ADVENTURE_ENABLE_STRONG_INLINE
#define ADVENTURE_STRONG_INLINE inline __attribute__((always_inline))
#else
#define ADVENTURE_STRONG_INLINE inline
#endif
#endif

/// Turn of/off thread-local global tapes.
/**
 * Only applies to the static global tape instance obtained via
 * #adventure::get_tape() or #adventure::Tape::get_tape(). Tapes created
 * manually are always local to the thread that created them.
 */
#ifndef ADVENTURE_ENABLE_THREAD_LOCAL
#define ADVENTURE_ENABLE_THREAD_LOCAL 1
#endif

/// Alias for the `thread_local` keyword, plus potential attributes.
#ifndef ADVENTURE_THREAD_LOCAL
#if ADVENTURE_ENABLE_THREAD_LOCAL
#define ADVENTURE_THREAD_LOCAL thread_local
#else
#define ADVENTURE_THREAD_LOCAL
#endif
#endif

/// Whether subexpressions will be stored by reference.
/**
 * @note With the default reference storage, expressions must be evaluated
 *  immediately. Do not retain an expression or use it as a subexpression in a
 *  later statement, as this can leave dangling references. Disable this option
 *  to store subexpressions by value instead.
 */
#ifndef ADVENTURE_STORE_SUBEXPRESSIONS_BY_REFERENCE
#define ADVENTURE_STORE_SUBEXPRESSIONS_BY_REFERENCE 1
#endif

namespace adventure {

namespace detail {

#if ADVENTURE_STORE_SUBEXPRESSIONS_BY_REFERENCE
template <class T>
struct expression_storage {
  using type = const T &;
};
#else
template <class T>
struct expression_storage {
  using type = T;
};
#endif

/// Template for the type under which subexpressions are stored in expressions.
template <class T>
using expression_storage_t = typename expression_storage<T>::type;

}  // namespace detail

/// The concrete type that the library will use for tape indices.
using tape_index_t = ADVENTURE_TAPE_INDEX_TYPE;

// Compile-time sanity check. The index must be an unsigned integral type.
static_assert(std::is_integral_v<tape_index_t>,
              "ADVENTURE_TAPE_INDEX_TYPE must be an integral type");
static_assert(!std::is_signed_v<tape_index_t>,
              "ADVENTURE_TAPE_INDEX_TYPE must be unsigned (signed indices make "
              "overflow detection ambiguous)");

}  // namespace adventure
