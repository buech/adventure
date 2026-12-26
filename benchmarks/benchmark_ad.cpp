/*
 * Copyright (c) 2025 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#include <benchmark/benchmark.h>

#include <cmath>

#include "adventure/reverse.hpp"

namespace ad = adventure;

template <typename Scalar>
static void BM_Gradient(benchmark::State &state) {
  auto &tape = ad::get_tape<Scalar>();
  tape.clear();
  ad::Reverse<Scalar> x(Scalar(1.0));
  tape.register_input(x);
  ad::Reverse<Scalar> y = x * x * x + exp(x) + log(x) / Scalar(2.0) * x +
                          Scalar(2.0) * (x + Scalar(1.0));
  tape.register_output(y);

#ifdef ADVENTURE_ENABLE_LLVM_JIT
  tape.compile_jit();
#endif

  for (auto _ : state) {
    tape.reset_adj();
    tape.compute_primals();
    y.grad() = Scalar(1);
    tape.compute_adjoints();
    benchmark::DoNotOptimize(x.grad());
  }
  state.counters["tape_nodes"] =
      static_cast<double>(ad::get_tape<Scalar>().get_num_nodes());
}

// Register benchmarks for the required scalar types.
BENCHMARK_TEMPLATE(BM_Gradient, double);
BENCHMARK_TEMPLATE(BM_Gradient, float);

BENCHMARK_MAIN();
