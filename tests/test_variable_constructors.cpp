/*
 * Copyright (c) 2025 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#include <gtest/gtest.h>

#include <utility>  // std::move

#include "adventure/reverse.hpp"

namespace ad = adventure;

namespace {

using ScalarTypes = ::testing::Types<double, float>;

template <typename T>
class ReverseCtorTest : public ::testing::Test {
 public:
  using Scalar = T;
};
TYPED_TEST_SUITE(ReverseCtorTest, ScalarTypes);

// Helper utilities
namespace detail {

// Build a simple expression and return the result by value.
// The function is deliberately separate from the test body so that the
// copy-constructor is exercised when the temporary is returned.
template <typename Scalar>
ad::Reverse<Scalar> make_quadratic(const ad::Reverse<Scalar> &x) {
  // f(x) = x * x
  return x * x;  // returns a temporary variable
}

// Same as above but returns a leaf (no tape node) - useful for checking that
// copy-construction of a constant does not allocate a node.
template <typename Scalar>
ad::Reverse<Scalar> make_constant(Scalar v) {
  return ad::Reverse<Scalar>(v);  // default-constructed (invalid idx)
}

}  // namespace detail

TYPED_TEST(ReverseCtorTest, DefaultCtorIsInactive) {
  using Scalar = typename TestFixture::Scalar;

  ad::Reverse<Scalar> v;
  EXPECT_EQ(v.tape_index(), ad::Reverse<Scalar>::invalid_idx);
}

TYPED_TEST(ReverseCtorTest, CopyCtorInactive) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> a;
  std::size_t tape_size_before = tape.get_num_nodes();

  ad::Reverse<Scalar> b(a);
  EXPECT_EQ(b.tape_index(), ad::Reverse<Scalar>::invalid_idx);
  EXPECT_EQ(tape.get_num_nodes(), tape_size_before);
}

TYPED_TEST(ReverseCtorTest, CopyCtorLeaf) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> x(Scalar(1.0));
  tape.register_input(x);  // x becomes a leaf (idx = 0)

  std::size_t tape_size_before = tape.get_num_nodes();

  ad::Reverse<Scalar> y(x);  // copy ctor
  EXPECT_EQ(y.tape_index(), x.tape_index())
      << "Copy ctor must not allocate a new node";

  EXPECT_NE(x.get_tape_ptr(), nullptr);
  EXPECT_NE(y.get_tape_ptr(), nullptr);

  EXPECT_EQ(x.get_tape_ptr(), y.get_tape_ptr());
  EXPECT_EQ(x.get_tape_ptr(), &tape);
  EXPECT_EQ(y.get_tape_ptr(), &tape);

  EXPECT_EQ(tape.get_num_nodes(), tape_size_before);
}

// Copy-construction of a temporary returned from a function/operator.
// The returned object must keep the same index that was recorded inside
// the function.
TYPED_TEST(ReverseCtorTest, CopyCtorFromReturnedTemporary) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> x(Scalar(2.0));
  tape.register_input(x);

  // Record tape size before creating the temporary.
  std::size_t size_before = tape.get_num_nodes();

  // The function creates a temporary (x*x) and returns it.
  ad::Reverse<Scalar> y = detail::make_quadratic(x);

  // The temporary created inside make_quadratic should add exactly ONE new
  // node.
  EXPECT_EQ(tape.get_num_nodes(), size_before + 1);
  // y must refer to that node.
  EXPECT_NE(y.tape_index(), ad::Reverse<Scalar>::invalid_idx);
}

TYPED_TEST(ReverseCtorTest, MoveCtorTransfersNode) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> a(Scalar(5.0));
  tape.register_input(a);  // a is a leaf (idx = 0)

  ad::Reverse<Scalar> b(std::move(a));  // move ctor

  // b must now hold the original index.
  EXPECT_NE(b.tape_index(), ad::Reverse<Scalar>::invalid_idx);
  // a must be left in the null state.
  EXPECT_EQ(a.tape_index(), ad::Reverse<Scalar>::invalid_idx);

  EXPECT_EQ(a.get_tape_ptr(), nullptr);
  EXPECT_NE(b.get_tape_ptr(), nullptr);
  EXPECT_EQ(b.get_tape_ptr(), &tape);
}

TYPED_TEST(ReverseCtorTest, MoveCtorInactive) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> a;
  ad::Reverse<Scalar> b(std::move(a));

  EXPECT_EQ(b.tape_index(), ad::Reverse<Scalar>::invalid_idx);
  EXPECT_EQ(a.tape_index(), ad::Reverse<Scalar>::invalid_idx);
}

// Interaction with the backward pass - a copy-constructed leaf must
// behave exactly like the original (gradients are shared).
TYPED_TEST(ReverseCtorTest, CopyCtorSharesAdjoint) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> x(Scalar(3.0));
  tape.register_input(x);

  // y is a shallow copy of x.
  ad::Reverse<Scalar> y(x);

  // Use only y in a downstream computation.
  ad::Reverse<Scalar> f = y * y;  // f = y^2
  tape.register_output(f);
  f.grad() = Scalar(1);
  tape.compute_adjoints();

  // Because y and x share the same tape node, both must have the same
  // gradient (2 * original value).
  Scalar expected = Scalar(2) * x.value();
  EXPECT_EQ(x.grad(), expected);
  EXPECT_EQ(y.grad(), expected);
}

TYPED_TEST(ReverseCtorTest, CopyCtorConstant) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> c = detail::make_constant<Scalar>(Scalar(7.0));
  std::size_t tape_size_before = tape.get_num_nodes();

  ad::Reverse<Scalar> d(c);
  EXPECT_EQ(d.tape_index(), ad::Reverse<Scalar>::invalid_idx);
  EXPECT_EQ(tape.get_num_nodes(), tape_size_before);
}

TYPED_TEST(ReverseCtorTest, SelfCopyCtorNoEffect) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> v(Scalar(1.0));
  tape.register_input(v);
  std::size_t idx_before = v.tape_index();
  std::size_t tape_before = tape.get_num_nodes();

  ad::Reverse<Scalar> w(v);
  EXPECT_EQ(w.tape_index(), idx_before);
  EXPECT_EQ(tape.get_num_nodes(), tape_before);
}

TYPED_TEST(ReverseCtorTest, CopyCtorNonLeaf) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> x(Scalar(2.0));
  tape.register_input(x);

  // Build a non-leaf node.
  ad::Reverse<Scalar> y = x + Scalar(3.0);
  std::size_t tape_size_before = tape.get_num_nodes();

  // Copy-construct y.
  ad::Reverse<Scalar> z(y);
  EXPECT_EQ(z.tape_index(), y.tape_index());
  EXPECT_EQ(tape.get_num_nodes(), tape_size_before);
}

TYPED_TEST(ReverseCtorTest, MoveCtorNonLeaf) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> x(Scalar(2.0));
  tape.register_input(x);

  ad::Reverse<Scalar> y = x * Scalar(5.0);
  std::size_t idx_before = y.tape_index();

  ad::Reverse<Scalar> z(std::move(y));
  EXPECT_EQ(z.tape_index(), idx_before);
  EXPECT_EQ(y.tape_index(), ad::Reverse<Scalar>::invalid_idx);
}

TYPED_TEST(ReverseCtorTest, CopyCtorDoesNotGrowTape) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> x(Scalar(1.0));
  tape.register_input(x);

  std::size_t size_before = tape.get_num_nodes();

  ad::Reverse<Scalar> a(x);
  ad::Reverse<Scalar> b(a);
  [[maybe_unused]] ad::Reverse<Scalar> c(b);

  EXPECT_EQ(tape.get_num_nodes(), size_before);
}

TYPED_TEST(ReverseCtorTest, MoveCtorDoesNotGrowTape) {
  using Scalar = typename TestFixture::Scalar;

  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> x(Scalar(1.0));
  tape.register_input(x);

  std::size_t size_before = tape.get_num_nodes();

  ad::Reverse<Scalar> a(std::move(x));
  EXPECT_EQ(tape.get_num_nodes(), size_before);
}

}  // namespace
