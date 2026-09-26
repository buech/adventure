/*
 * Copyright (c) 2026 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <type_traits>
#include <utility>

#include "adventure/expr.hpp"
#include "adventure/forward.hpp"

namespace ad = adventure;

namespace {

using ScalarTypes = ::testing::Types<double, float>;

template <typename T>
class ForwardTest : public ::testing::Test {
 public:
  using Scalar = T;
  using AD = ad::Forward<Scalar, 3>;
};
TYPED_TEST_SUITE(ForwardTest, ScalarTypes);

template <typename Scalar, std::size_t N>
void expect_derivatives(const std::array<Scalar, N> &actual,
                        const std::array<Scalar, N> &expected) {
  for (std::size_t i = 0; i < N; ++i) EXPECT_EQ(actual[i], expected[i]);
}

TYPED_TEST(ForwardTest, DefaultCtorIsZeroInitialized) {
  using AD = typename TestFixture::AD;

  AD value;

  EXPECT_EQ(value.value(), 0);
  expect_derivatives(value.grad(),
                     std::array<typename TestFixture::Scalar, 3>{});
}

TYPED_TEST(ForwardTest, ScalarCtorInitializesDerivativesToZero) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;

  AD value(Scalar(4));

  EXPECT_EQ(value.value(), Scalar(4));
  expect_derivatives(value.grad(), std::array<Scalar, 3>{});
}

TYPED_TEST(ForwardTest, ValueAndDerivativesCtorCopiesState) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const std::array<Scalar, 3> derivatives{Scalar(1), Scalar(2), Scalar(3)};

  AD value(Scalar(4), derivatives);

  EXPECT_EQ(value.value(), Scalar(4));
  expect_derivatives(value.grad(), derivatives);
}

TYPED_TEST(ForwardTest, CopyCtorCopiesState) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const std::array<Scalar, 3> derivatives{Scalar(1), Scalar(2), Scalar(3)};
  AD source(Scalar(4), derivatives);

  AD copy(source);

  EXPECT_EQ(copy.value(), source.value());
  expect_derivatives(copy.grad(), source.grad());
}

TYPED_TEST(ForwardTest, MoveCtorTransfersStateAndResetsSourceValue) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const std::array<Scalar, 3> derivatives{Scalar(1), Scalar(2), Scalar(3)};
  AD source(Scalar(4), derivatives);

  AD moved(std::move(source));

  EXPECT_EQ(moved.value(), Scalar(4));
  expect_derivatives(moved.grad(), derivatives);
  EXPECT_EQ(source.value(), Scalar(0));
}

TYPED_TEST(ForwardTest, CopyAssignmentCopiesState) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const std::array<Scalar, 3> derivatives{Scalar(1), Scalar(2), Scalar(3)};
  AD source(Scalar(4), derivatives);
  AD target(Scalar(8), {Scalar(7), Scalar(6), Scalar(5)});

  target = source;

  EXPECT_EQ(target.value(), Scalar(4));
  expect_derivatives(target.grad(), derivatives);
}

TYPED_TEST(ForwardTest, MoveAssignmentTransfersStateAndResetsSourceValue) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const std::array<Scalar, 3> derivatives{Scalar(1), Scalar(2), Scalar(3)};
  AD source(Scalar(4), derivatives);
  AD target(Scalar(8));

  target = std::move(source);

  EXPECT_EQ(target.value(), Scalar(4));
  expect_derivatives(target.grad(), derivatives);
  EXPECT_EQ(source.value(), Scalar(0));
}

TYPED_TEST(ForwardTest, ScalarAssignmentResetsDerivatives) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD value(Scalar(4), {Scalar(1), Scalar(2), Scalar(3)});

  value = Scalar(7);

  EXPECT_EQ(value.value(), Scalar(7));
  expect_derivatives(value.grad(), std::array<Scalar, 3>{});
}

TYPED_TEST(ForwardTest, ExpressionCtorPropagatesDerivatives) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const Scalar x_value = Scalar(2);
  const Scalar y_value = Scalar(3);
  AD x(x_value, {Scalar(1), Scalar(2), Scalar(3)});
  AD y(y_value, {Scalar(4), Scalar(5), Scalar(6)});

  AD result = x * y + sin(x);
  const Scalar tolerance =
      std::is_same_v<Scalar, float> ? Scalar(1e-5) : Scalar(1e-12);

  EXPECT_NEAR(result.value(), x_value * y_value + std::sin(x_value), tolerance);
  EXPECT_NEAR(result.grad()[0],
              y_value + x_value * Scalar(4) + std::cos(x_value), tolerance);
  EXPECT_NEAR(
      result.grad()[1],
      y_value * Scalar(2) + x_value * Scalar(5) + std::cos(x_value) * Scalar(2),
      tolerance);
  EXPECT_NEAR(
      result.grad()[2],
      y_value * Scalar(3) + x_value * Scalar(6) + std::cos(x_value) * Scalar(3),
      tolerance);
}

TYPED_TEST(ForwardTest, ExpressionCtorFromConstantHasZeroDerivatives) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;

  AD value(ad::ConstExpr<Scalar>{Scalar(7)});

  EXPECT_EQ(value.value(), Scalar(7));
  expect_derivatives(value.grad(), std::array<Scalar, 3>{});
}

TYPED_TEST(ForwardTest, BinaryArithmeticWithForwardOperands) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD x(Scalar(6), {Scalar(1), Scalar(2), Scalar(3)});
  AD y(Scalar(2), {Scalar(4), Scalar(5), Scalar(6)});

  AD sum = x + y;
  AD difference = x - y;
  AD product = x * y;
  AD quotient = x / y;

  EXPECT_EQ(sum.value(), Scalar(8));
  expect_derivatives(sum.grad(), {Scalar(5), Scalar(7), Scalar(9)});
  EXPECT_EQ(difference.value(), Scalar(4));
  expect_derivatives(difference.grad(), {Scalar(-3), Scalar(-3), Scalar(-3)});
  EXPECT_EQ(product.value(), Scalar(12));
  expect_derivatives(product.grad(), {Scalar(26), Scalar(34), Scalar(42)});
  EXPECT_EQ(quotient.value(), Scalar(3));
  expect_derivatives(quotient.grad(),
                     {Scalar(-5.5), Scalar(-6.5), Scalar(-7.5)});
}

TYPED_TEST(ForwardTest, BinaryArithmeticWithScalarOnRight) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const std::array<Scalar, 3> derivatives{Scalar(1), Scalar(2), Scalar(3)};
  AD x(Scalar(6), derivatives);

  AD sum = x + Scalar(2);
  AD difference = x - Scalar(2);
  AD product = x * Scalar(2);
  AD quotient = x / Scalar(2);

  EXPECT_EQ(sum.value(), Scalar(8));
  expect_derivatives(sum.grad(), derivatives);
  EXPECT_EQ(difference.value(), Scalar(4));
  expect_derivatives(difference.grad(), derivatives);
  EXPECT_EQ(product.value(), Scalar(12));
  expect_derivatives(product.grad(), {Scalar(2), Scalar(4), Scalar(6)});
  EXPECT_EQ(quotient.value(), Scalar(3));
  expect_derivatives(quotient.grad(), {Scalar(0.5), Scalar(1), Scalar(1.5)});
}

TYPED_TEST(ForwardTest, BinaryArithmeticWithScalarOnLeft) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const std::array<Scalar, 3> derivatives{Scalar(1), Scalar(2), Scalar(3)};
  AD x(Scalar(6), derivatives);
  const Scalar tolerance =
      std::is_same_v<Scalar, float> ? Scalar(1e-5) : Scalar(1e-12);

  AD sum = Scalar(10) + x;
  AD difference = Scalar(10) - x;
  AD product = Scalar(10) * x;
  AD quotient = Scalar(10) / x;

  EXPECT_EQ(sum.value(), Scalar(16));
  expect_derivatives(sum.grad(), derivatives);
  EXPECT_EQ(difference.value(), Scalar(4));
  expect_derivatives(difference.grad(), {Scalar(-1), Scalar(-2), Scalar(-3)});
  EXPECT_EQ(product.value(), Scalar(60));
  expect_derivatives(product.grad(), {Scalar(10), Scalar(20), Scalar(30)});
  EXPECT_NEAR(quotient.value(), Scalar(10) / Scalar(6), tolerance);
  EXPECT_NEAR(quotient.grad()[0], -Scalar(10) / Scalar(36), tolerance);
  EXPECT_NEAR(quotient.grad()[1], -Scalar(20) / Scalar(36), tolerance);
  EXPECT_NEAR(quotient.grad()[2], -Scalar(30) / Scalar(36), tolerance);
}

TYPED_TEST(ForwardTest, IntegerLiteralArithmeticAndComparisons) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD value(Scalar(2), {Scalar(1), Scalar(2), Scalar(3)});

  AD right_subtraction = value - 1;
  AD left_subtraction = 1 - value;

  EXPECT_EQ(right_subtraction.value(), Scalar(1));
  expect_derivatives(right_subtraction.grad(),
                     {Scalar(1), Scalar(2), Scalar(3)});
  EXPECT_EQ(left_subtraction.value(), Scalar(-1));
  expect_derivatives(left_subtraction.grad(),
                     {Scalar(-1), Scalar(-2), Scalar(-3)});
  EXPECT_TRUE(value < 3);
  EXPECT_TRUE(1 < value);
  EXPECT_TRUE(value >= 2);
  EXPECT_TRUE(2 >= value);
}

TYPED_TEST(ForwardTest, UnaryMinusNegatesValueAndDerivatives) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD x(Scalar(6), {Scalar(1), Scalar(2), Scalar(3)});

  AD negative = -x;

  EXPECT_EQ(negative.value(), Scalar(-6));
  expect_derivatives(negative.grad(), {Scalar(-1), Scalar(-2), Scalar(-3)});
}

TYPED_TEST(ForwardTest, UnaryMathFunctionsPropagateDerivatives) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const Scalar x_value = Scalar(0.5);
  AD x(x_value, {Scalar(1), Scalar(2), Scalar(3)});
  const Scalar tolerance =
      std::is_same_v<Scalar, float> ? Scalar(1e-5) : Scalar(1e-12);
  const auto expect_result = [&](const AD &result, Scalar expected_value,
                                 Scalar derivative) {
    EXPECT_NEAR(result.value(), expected_value, tolerance);
    for (std::size_t i = 0; i < 3; ++i)
      EXPECT_NEAR(result.grad()[i], derivative * x.grad()[i], tolerance);
  };

  expect_result(ad::sin(x), std::sin(x_value), std::cos(x_value));
  expect_result(ad::cos(x), std::cos(x_value), -std::sin(x_value));
  expect_result(ad::exp(x), std::exp(x_value), std::exp(x_value));
  expect_result(ad::log(x), std::log(x_value), Scalar(1) / x_value);
  expect_result(ad::log10(x), std::log10(x_value),
                Scalar(1) / (x_value * std::log(Scalar(10))));
  expect_result(ad::tanh(x), std::tanh(x_value),
                Scalar(1) - std::tanh(x_value) * std::tanh(x_value));
  expect_result(ad::tan(x), std::tan(x_value),
                Scalar(1) / (std::cos(x_value) * std::cos(x_value)));
  expect_result(ad::abs(x), std::abs(x_value), Scalar(1));
  expect_result(ad::sqrt(x), std::sqrt(x_value),
                Scalar(0.5) / std::sqrt(x_value));
  expect_result(
      ad::cbrt(x), std::cbrt(x_value),
      Scalar(1) / (Scalar(3) * std::cbrt(x_value) * std::cbrt(x_value)));
  expect_result(ad::atan(x), std::atan(x_value),
                Scalar(1) / (Scalar(1) + x_value * x_value));

  AD negative(-x_value, {Scalar(1), Scalar(2), Scalar(3)});
  expect_result(ad::abs(negative), std::abs(x_value), Scalar(-1));
}

TYPED_TEST(ForwardTest, PowOverloadsPropagateDerivatives) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const Scalar x_value = Scalar(2);
  const Scalar y_value = Scalar(3);
  AD x(x_value, {Scalar(1), Scalar(2), Scalar(3)});
  AD y(y_value, {Scalar(4), Scalar(5), Scalar(6)});
  const Scalar tolerance =
      std::is_same_v<Scalar, float> ? Scalar(1e-5) : Scalar(1e-12);

  AD variable_base_and_exponent = ad::pow(x, y);
  AD variable_base = ad::pow(x, y_value);
  AD variable_exponent = ad::pow(x_value, y);

  const Scalar value = std::pow(x_value, y_value);
  const Scalar base_derivative =
      y_value * std::pow(x_value, y_value - Scalar(1));
  const Scalar exponent_derivative = value * std::log(x_value);
  EXPECT_NEAR(variable_base_and_exponent.value(), value, tolerance);
  EXPECT_NEAR(variable_base.value(), value, tolerance);
  EXPECT_NEAR(variable_exponent.value(), value, tolerance);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(
        variable_base_and_exponent.grad()[i],
        base_derivative * x.grad()[i] + exponent_derivative * y.grad()[i],
        tolerance);
    EXPECT_NEAR(variable_base.grad()[i], base_derivative * x.grad()[i],
                tolerance);
    EXPECT_NEAR(variable_exponent.grad()[i], exponent_derivative * y.grad()[i],
                tolerance);
  }
}

TYPED_TEST(ForwardTest, MinMaxAndClampOverloadsPropagateDerivatives) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD x(Scalar(2), {Scalar(1), Scalar(2), Scalar(3)});
  AD y(Scalar(4), {Scalar(4), Scalar(5), Scalar(6)});
  AD lo(Scalar(1), {Scalar(7), Scalar(8), Scalar(9)});
  AD hi(Scalar(3), {Scalar(10), Scalar(11), Scalar(12)});

  const auto expect_state = [](const AD &actual, Scalar expected_value,
                               const std::array<Scalar, 3> &expected_grad) {
    EXPECT_EQ(actual.value(), expected_value);
    expect_derivatives(actual.grad(), expected_grad);
  };
  const std::array<Scalar, 3> x_grad{Scalar(1), Scalar(2), Scalar(3)};
  const std::array<Scalar, 3> y_grad{Scalar(4), Scalar(5), Scalar(6)};
  const std::array<Scalar, 3> zero_grad{};

  expect_state(ad::min(x, y), Scalar(2), x_grad);
  expect_state(ad::min(x, Scalar(3)), Scalar(2), x_grad);
  expect_state(ad::min(Scalar(5), y), Scalar(4), y_grad);
  expect_state(ad::max(x, y), Scalar(4), y_grad);
  expect_state(ad::max(x, Scalar(1)), Scalar(2), x_grad);
  expect_state(ad::max(Scalar(1), y), Scalar(4), y_grad);

  expect_state(ad::clamp(x, lo, hi), Scalar(2), x_grad);
  expect_state(ad::clamp(x, lo, Scalar(3)), Scalar(2), x_grad);
  expect_state(ad::clamp(x, Scalar(1), hi), Scalar(2), x_grad);
  expect_state(ad::clamp(x, Scalar(1), Scalar(3)), Scalar(2), x_grad);
  expect_state(ad::clamp(Scalar(2), lo, hi), Scalar(2), zero_grad);
  expect_state(ad::clamp(Scalar(2), lo, Scalar(3)), Scalar(2), zero_grad);
  expect_state(ad::clamp(Scalar(2), Scalar(1), hi), Scalar(2), zero_grad);

  AD below(Scalar(0), {Scalar(1), Scalar(2), Scalar(3)});
  AD above(Scalar(5), {Scalar(1), Scalar(2), Scalar(3)});
  expect_state(ad::clamp(below, lo, hi), Scalar(1), lo.grad());
  expect_state(ad::clamp(above, lo, hi), Scalar(3), hi.grad());
}

TYPED_TEST(ForwardTest, ComparisonOperatorsWithForwardOperands) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD lower(Scalar(2));
  AD equal(Scalar(2));
  AD greater(Scalar(3));

  EXPECT_TRUE(lower == equal);
  EXPECT_FALSE(lower != equal);
  EXPECT_TRUE(lower < greater);
  EXPECT_TRUE(lower <= equal);
  EXPECT_TRUE(greater > lower);
  EXPECT_TRUE(greater >= equal);
  EXPECT_FALSE(lower == greater);
  EXPECT_TRUE(lower != greater);
  EXPECT_FALSE(greater < lower);
  EXPECT_FALSE(greater <= lower);
  EXPECT_FALSE(lower > greater);
  EXPECT_FALSE(lower >= greater);
}

TYPED_TEST(ForwardTest, ComparisonOperatorsWithScalarsOnEitherSide) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD value(Scalar(2));

  EXPECT_TRUE(value == Scalar(2));
  EXPECT_TRUE(Scalar(2) == value);
  EXPECT_TRUE(value != Scalar(3));
  EXPECT_TRUE(Scalar(3) != value);
  EXPECT_TRUE(value < Scalar(3));
  EXPECT_TRUE(Scalar(1) < value);
  EXPECT_TRUE(value <= Scalar(2));
  EXPECT_TRUE(Scalar(2) <= value);
  EXPECT_TRUE(value > Scalar(1));
  EXPECT_TRUE(Scalar(3) > value);
  EXPECT_TRUE(value >= Scalar(2));
  EXPECT_TRUE(Scalar(2) >= value);
}

TYPED_TEST(ForwardTest, ScalarCompoundAssignmentsUpdateDerivatives) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD value(Scalar(6), {Scalar(1), Scalar(2), Scalar(3)});

  value += Scalar(2);
  EXPECT_EQ(value.value(), Scalar(8));
  expect_derivatives(value.grad(), {Scalar(1), Scalar(2), Scalar(3)});

  value -= Scalar(2);
  EXPECT_EQ(value.value(), Scalar(6));
  expect_derivatives(value.grad(), {Scalar(1), Scalar(2), Scalar(3)});

  value *= Scalar(2);
  EXPECT_EQ(value.value(), Scalar(12));
  expect_derivatives(value.grad(), {Scalar(2), Scalar(4), Scalar(6)});

  value /= Scalar(2);
  EXPECT_EQ(value.value(), Scalar(6));
  expect_derivatives(value.grad(), {Scalar(1), Scalar(2), Scalar(3)});
}

TYPED_TEST(ForwardTest, ExpressionCompoundAssignmentsUpdateDerivatives) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD y(Scalar(2), {Scalar(4), Scalar(5), Scalar(6)});
  AD sum(Scalar(6), {Scalar(1), Scalar(2), Scalar(3)});
  AD difference(Scalar(6), {Scalar(1), Scalar(2), Scalar(3)});
  AD product(Scalar(6), {Scalar(1), Scalar(2), Scalar(3)});
  AD quotient(Scalar(6), {Scalar(1), Scalar(2), Scalar(3)});

  sum += y;
  difference -= y;
  product *= y;
  quotient /= y;

  EXPECT_EQ(sum.value(), Scalar(8));
  expect_derivatives(sum.grad(), {Scalar(5), Scalar(7), Scalar(9)});
  EXPECT_EQ(difference.value(), Scalar(4));
  expect_derivatives(difference.grad(), {Scalar(-3), Scalar(-3), Scalar(-3)});
  EXPECT_EQ(product.value(), Scalar(12));
  expect_derivatives(product.grad(), {Scalar(26), Scalar(34), Scalar(42)});
  EXPECT_EQ(quotient.value(), Scalar(3));
  expect_derivatives(quotient.grad(),
                     {Scalar(-5.5), Scalar(-6.5), Scalar(-7.5)});
}

TYPED_TEST(ForwardTest, ExpressionAssignmentReplacesState) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  AD value(Scalar(2), {Scalar(1), Scalar(2), Scalar(3)});

  value = value * value + Scalar(2) * value;

  EXPECT_EQ(value.value(), Scalar(8));
  expect_derivatives(value.grad(),
                     std::array<Scalar, 3>{Scalar(6), Scalar(12), Scalar(18)});
}

TYPED_TEST(ForwardTest, SelfCopyAssignmentHasNoEffect) {
  using Scalar = typename TestFixture::Scalar;
  using AD = typename TestFixture::AD;
  const std::array<Scalar, 3> derivatives{Scalar(1), Scalar(2), Scalar(3)};
  AD value(Scalar(4), derivatives);

  value = value;

  EXPECT_EQ(value.value(), Scalar(4));
  expect_derivatives(value.grad(), derivatives);
}

}  // namespace

TEST(Forward, BasicAD) {
  using Scalar = double;
  using AD = ad::Forward<Scalar, 3>;

  Scalar vx{3.0};
  Scalar vy{2.5};
  Scalar vz{5.3};

  Scalar dx{1.2};
  Scalar dy{2.3};
  Scalar dz{3.4};

  AD x(vx, {dx, 0, 0});
  AD y(vy, {0, dy, 0});
  AD z(vz, {0, 0, dz});

  AD r = 2 * z * sin(x * y);

  EXPECT_DOUBLE_EQ(r.grad()[0], dx * 2 * vz * std::cos(vx * vy) * vy);
  EXPECT_DOUBLE_EQ(r.grad()[1], dy * 2 * vz * std::cos(vx * vy) * vx);
  EXPECT_DOUBLE_EQ(r.grad()[2], dz * 2 * std::sin(vx * vy));
}
