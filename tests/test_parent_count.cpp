/*
 * Copyright (c) 2025 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#include "adventure/expr.hpp"
#include "adventure/reverse.hpp"

namespace ad = adventure;

static_assert(ad::detail::parent_count<ad::ConstExpr<double>>::value == 0,
              "ConstExpr should have 0 parents");
static_assert(ad::detail::parent_count<ad::Reverse<double>>::value == 1,
              "Reverse should have 1 parent");
static_assert(ad::detail::parent_count<
                  ad::BinExpr<ad::AddOp, ad::Reverse<double>,
                              ad::ConstExpr<double>, double>>::value == 1,
              "Binary node with one leaf and one const should have 1 parent");
static_assert(
    ad::detail::parent_count<
        ad::UnaryExpr<ad::SinOp, ad::Reverse<double>, double>>::value == 1,
    "SinExpr of a variable should have 1 parent");
static_assert(ad::detail::parent_count<
                  ad::UnaryExpr<ad::LogOp,
                                ad::BinExpr<ad::MulOp, ad::Reverse<double>,
                                            ad::Reverse<double>, double>,
                                double>>::value == 2,
              "LogExpr of a binary product should have 2 parents");
