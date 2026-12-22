/*
 * Copyright (c) 2025 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#include <gtest/gtest.h>

#include "adventure/expr.hpp"
#include "adventure/tape.hpp"
#include "adventure/variable.hpp"

namespace ad = adventure;

TEST(MultipleExpressions, VariableReuse) {
  using Scalar = double;

  // 1. Fresh tape and a single input variable.
  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Variable<Scalar> x(Scalar(3.0));
  tape.register_input(x);  // x becomes leaf node

  // 2. First expression: y = x * x
  ad::Variable<Scalar> y = x * x;  // binary node

  // 3. Second expression that re-uses y: z = y + x
  ad::Variable<Scalar> z = y + x;  // another binary node

  // Seed the output and run compute_adjoints.
  tape.register_output(z);
  z.grad() = Scalar(1);
  tape.compute_adjoints();

  // 4. Verify gradients.
  // dz/dx = 2*x + 1  (x = 3 -> 7)
  EXPECT_DOUBLE_EQ(x.grad(), Scalar(2) * Scalar(3.0) + Scalar(1));

  // dz/dy = 1 (the seed propagates unchanged to y)
  EXPECT_DOUBLE_EQ(y.grad(), Scalar(1));

  // 5. Verify tape size.
  // Expected nodes: (1) leaf (x), (2) y = x*x, (3) z = y+x, (4) unary after
  // register_output(z)
  EXPECT_EQ(tape.get_num_nodes(), 4u);
}
