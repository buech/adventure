/*
 * Copyright (c) 2025-2026 Adam Buechner
 *
 * Licensed under the Apache License 2.0, or, at your option, the MIT License.
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#pragma once

#ifdef ADVENTURE_ENABLE_LLVM_JIT

#include <llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Scalar/EarlyCSE.h>
#include <llvm/Transforms/Scalar/GVN.h>
#include <llvm/Transforms/Scalar/Reassociate.h>
#include <llvm/Transforms/Scalar/SimplifyCFG.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <type_traits>

#include "adventure/config.hpp"
#include "adventure/ops.hpp"
#include "adventure/tape.hpp"

namespace adventure {

// Forward declaration
template <typename T>
class Tape;

namespace jit {

template <typename T>
using PrimalKernel = void (*)(T * /*primals*/);

template <typename T>
using BackwardKernel = void (*)(const T * /*primals*/, T * /*adj*/);

/// JIT compilation and execution engine for Tape operations using LLVM ORC JIT.
template <typename T>
class TapeJITBackend {
 public:
  TapeJITBackend() = default;

  TapeJITBackend(const TapeJITBackend &) = delete;
  TapeJITBackend &operator=(const TapeJITBackend &) = delete;

  TapeJITBackend(TapeJITBackend &&) noexcept = default;
  TapeJITBackend &operator=(TapeJITBackend &&) noexcept = default;

  /// Ensure native target is initialized once.
  static void initialize_llvm() {
    static bool initialized = []() {
      llvm::InitializeNativeTarget();
      llvm::InitializeNativeTargetAsmPrinter();
      return true;
    }();
    (void)initialized;
  }

  /// Check if the JIT has compiled kernels available.
  [[nodiscard]] bool is_compiled() const noexcept {
    return primal_fn_ != nullptr && backward_fn_ != nullptr;
  }

  /// Invalidate and reset any previously compiled kernels.
  void reset() noexcept {
    primal_fn_ = nullptr;
    backward_fn_ = nullptr;
    jit_.reset();
  }

  /// Compile the given tape's forward and backward graph into native machine
  /// code.
  bool compile(const Tape<T> &tape, bool optimize = true) {
    if (tape.primals_.empty()) {
      reset();
      return false;
    }

    initialize_llvm();

    auto jit_builder = llvm::orc::LLJITBuilder();
    auto jtmb = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (jtmb) {
      jtmb->setCodeGenOptLevel(llvm::CodeGenOptLevel::Aggressive);
      jit_builder.setJITTargetMachineBuilder(std::move(*jtmb));
    } else {
      llvm::consumeError(jtmb.takeError());
    }

    auto jit_or_err = jit_builder.create();
    if (!jit_or_err) {
      llvm::consumeError(jit_or_err.takeError());
      return false;
    }
    jit_ = std::move(*jit_or_err);

    auto ctx = std::make_unique<llvm::LLVMContext>();
    auto mod = std::make_unique<llvm::Module>("adventure_tape_jit", *ctx);

    emit_primal_function(*mod, *ctx, tape);
    emit_backward_function(*mod, *ctx, tape);

    if (optimize) {
      optimize_module(*mod);
    }

    llvm::orc::ThreadSafeModule tsm(std::move(mod), std::move(ctx));
    if (auto err = jit_->addIRModule(std::move(tsm))) {
      llvm::consumeError(std::move(err));
      reset();
      return false;
    }

    auto primal_sym = jit_->lookup("tape_primal_kernel");
    auto backward_sym = jit_->lookup("tape_backward_kernel");

    if (!primal_sym || !backward_sym) {
      if (!primal_sym) llvm::consumeError(primal_sym.takeError());
      if (!backward_sym) llvm::consumeError(backward_sym.takeError());
      reset();
      return false;
    }

    primal_fn_ = primal_sym->template toPtr<PrimalKernel<T>>();
    backward_fn_ = backward_sym->template toPtr<BackwardKernel<T>>();
    return true;
  }

  /// Execute the compiled primal kernel.
  void run_primal(T *primals) const noexcept {
    assert(primal_fn_ != nullptr && "Tape JIT primal kernel not compiled");
    primal_fn_(primals);
  }

  /// Execute the compiled backward kernel.
  void run_backward(const T *primals, T *adj) const noexcept {
    assert(backward_fn_ != nullptr && "Tape JIT backward kernel not compiled");
    backward_fn_(primals, adj);
  }

 private:
  std::unique_ptr<llvm::orc::LLJIT> jit_{nullptr};
  PrimalKernel<T> primal_fn_{nullptr};
  BackwardKernel<T> backward_fn_{nullptr};

  static llvm::Type *get_scalar_type(llvm::LLVMContext &ctx) {
    if constexpr (std::is_same_v<T, float>) {
      return llvm::Type::getFloatTy(ctx);
    } else {
      static_assert(std::is_same_v<T, double>,
                    "Only float and double are supported for Tape JIT");
      return llvm::Type::getDoubleTy(ctx);
    }
  }

  static void optimize_module(llvm::Module &mod) {
    llvm::PassBuilder pb;
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;

    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);

    // Target passes for straight-line AD DAGs: avoids full CGSCC/loop pipeline
    // overhead.
    llvm::FunctionPassManager fpm;
    fpm.addPass(llvm::EarlyCSEPass(true /* enable MemorySSA */));
    fpm.addPass(llvm::ReassociatePass());
    fpm.addPass(llvm::GVNPass());
    fpm.addPass(llvm::InstCombinePass());
    fpm.addPass(llvm::SimplifyCFGPass());

    llvm::ModulePassManager mpm;
    mpm.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
    mpm.run(mod, mam);
  }

  static llvm::FunctionCallee get_math_function(llvm::Module &mod,
                                                llvm::LLVMContext &ctx,
                                                llvm::Type *scalarTy,
                                                const char *doubleName,
                                                const char *floatName) {
    const char *fnName = std::is_same_v<T, float> ? floatName : doubleName;
    auto fnTy = llvm::FunctionType::get(scalarTy, {scalarTy}, false);
    return mod.getOrInsertFunction(fnName, fnTy);
  }

  static void emit_primal_function(llvm::Module &mod, llvm::LLVMContext &ctx,
                                   const Tape<T> &tape) {
    llvm::Type *scalarTy = get_scalar_type(ctx);
    llvm::Type *ptrTy = llvm::PointerType::getUnqual(ctx);

    llvm::FunctionType *fnTy =
        llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), {ptrTy}, false);
    llvm::Function *fn = llvm::Function::Create(
        fnTy, llvm::Function::ExternalLinkage, "tape_primal_kernel", mod);

    fn->addParamAttr(1, llvm::Attribute::NoAlias);

    llvm::BasicBlock *bb = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::IRBuilder<> builder(bb);

    llvm::Value *primalsBase = fn->getArg(0);

    // Pre-declare / cache math intrinsics and functions
    llvm::Function *sinFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::sin, {scalarTy});
    llvm::Function *cosFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::cos, {scalarTy});
    llvm::Function *expFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::exp, {scalarTy});
    llvm::Function *logFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::log, {scalarTy});
    llvm::Function *log10Fn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::log10, {scalarTy});
    llvm::Function *minFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::minnum, {scalarTy});
    llvm::Function *maxFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::maxnum, {scalarTy});
    llvm::Function *fabsFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::fabs, {scalarTy});
    llvm::Function *sqrtFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::sqrt, {scalarTy});
    llvm::Function *powFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::pow, {scalarTy});
    auto tanhFn = get_math_function(mod, ctx, scalarTy, "tanh", "tanhf");
    auto tanFn = get_math_function(mod, ctx, scalarTy, "tan", "tanf");
    auto atanFn = get_math_function(mod, ctx, scalarTy, "atan", "atanf");
    auto cbrtFn = get_math_function(mod, ctx, scalarTy, "cbrt", "cbrtf");

    // Helper to load primals[idx]
    auto loadPrimal = [&](std::size_t idx) -> llvm::Value * {
      llvm::Value *ptr =
          builder.CreateGEP(scalarTy, primalsBase, builder.getInt64(idx));
      return builder.CreateLoad(scalarTy, ptr);
    };

    // Helper to store primals[idx]
    auto storePrimal = [&](std::size_t idx, llvm::Value *val) {
      llvm::Value *ptr =
          builder.CreateGEP(scalarTy, primalsBase, builder.getInt64(idx));
      builder.CreateStore(val, ptr);
    };

    std::size_t arg_idx = 0;

    for (std::size_t i = 0; i < tape.ops_.size(); ++i) {
      const detail::OpCode op = tape.ops_[i];
      llvm::Value *res = nullptr;

      switch (op) {
        case detail::OpCode::CONSTANT:
        case detail::OpCode::LEAF:
          break;

        case detail::OpCode::COPY: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = loadPrimal(p);
          break;
        }

        case detail::OpCode::ADD: {
          tape_index_t lhs = tape.operands_[arg_idx++];
          tape_index_t rhs = tape.operands_[arg_idx++];
          res = builder.CreateFAdd(loadPrimal(lhs), loadPrimal(rhs));
          break;
        }

        case detail::OpCode::SUB: {
          tape_index_t lhs = tape.operands_[arg_idx++];
          tape_index_t rhs = tape.operands_[arg_idx++];
          res = builder.CreateFSub(loadPrimal(lhs), loadPrimal(rhs));
          break;
        }

        case detail::OpCode::MUL: {
          tape_index_t lhs = tape.operands_[arg_idx++];
          tape_index_t rhs = tape.operands_[arg_idx++];
          res = builder.CreateFMul(loadPrimal(lhs), loadPrimal(rhs));
          break;
        }

        case detail::OpCode::DIV: {
          tape_index_t lhs = tape.operands_[arg_idx++];
          tape_index_t rhs = tape.operands_[arg_idx++];
          res = builder.CreateFDiv(loadPrimal(lhs), loadPrimal(rhs));
          break;
        }

        case detail::OpCode::MIN: {
          tape_index_t lhs = tape.operands_[arg_idx++];
          tape_index_t rhs = tape.operands_[arg_idx++];
          res = builder.CreateCall(minFn, {loadPrimal(lhs), loadPrimal(rhs)});
          break;
        }

        case detail::OpCode::MAX: {
          tape_index_t lhs = tape.operands_[arg_idx++];
          tape_index_t rhs = tape.operands_[arg_idx++];
          res = builder.CreateCall(maxFn, {loadPrimal(lhs), loadPrimal(rhs)});
          break;
        }

        case detail::OpCode::SIN: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(sinFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::COS: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(cosFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::EXP: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(expFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::LOG: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(logFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::LOG10: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(log10Fn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::TANH: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(tanhFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::TAN: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(tanFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::ATAN: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(atanFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::ABS: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(fabsFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::SQRT: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(sqrtFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::QBRT: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateCall(cbrtFn, {loadPrimal(p)});
          break;
        }

        case detail::OpCode::NEG: {
          tape_index_t p = tape.operands_[arg_idx++];
          res = builder.CreateFNeg(loadPrimal(p));
          break;
        }

        case detail::OpCode::POW: {
          tape_index_t lhs = tape.operands_[arg_idx++];
          tape_index_t rhs = tape.operands_[arg_idx++];
          res = builder.CreateCall(powFn, {loadPrimal(lhs), loadPrimal(rhs)});
          break;
        }

        case detail::OpCode::CLAMP: {
          tape_index_t x = tape.operands_[arg_idx++];
          tape_index_t lo = tape.operands_[arg_idx++];
          tape_index_t hi = tape.operands_[arg_idx++];
          llvm::Value *xVal = loadPrimal(x);
          llvm::Value *loVal = loadPrimal(lo);
          llvm::Value *hiVal = loadPrimal(hi);
          llvm::Value *below = builder.CreateFCmpOLT(xVal, loVal);
          llvm::Value *above = builder.CreateFCmpOGT(xVal, hiVal);
          llvm::Value *upperClamped = builder.CreateSelect(above, hiVal, xVal);
          res = builder.CreateSelect(below, loVal, upperClamped);
          break;
        }
      }

      if (res != nullptr) {
        storePrimal(i, res);
      }
    }

    builder.CreateRetVoid();
  }

  static void emit_backward_function(llvm::Module &mod, llvm::LLVMContext &ctx,
                                     const Tape<T> &tape) {
    const std::size_t num_nodes = tape.primals_.size();
    if (num_nodes == 0) return;

    llvm::Type *scalarTy = get_scalar_type(ctx);
    llvm::Type *ptrTy = llvm::PointerType::getUnqual(ctx);

    llvm::FunctionType *fnTy = llvm::FunctionType::get(
        llvm::Type::getVoidTy(ctx), {ptrTy, ptrTy}, false);
    llvm::Function *fn = llvm::Function::Create(
        fnTy, llvm::Function::ExternalLinkage, "tape_backward_kernel", mod);

    fn->addParamAttr(0, llvm::Attribute::NoAlias);
    fn->addParamAttr(0, llvm::Attribute::ReadOnly);

    fn->addParamAttr(1, llvm::Attribute::NoAlias);

    llvm::BasicBlock *bb = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::IRBuilder<> builder(bb);

    llvm::Value *primalsBase = fn->getArg(0);
    llvm::Value *adjBase = fn->getArg(1);

    // Pre-declare / cache math intrinsics and functions
    llvm::Function *cosFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::cos, {scalarTy});
    llvm::Function *sinFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::sin, {scalarTy});
    llvm::Function *expFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::exp, {scalarTy});
    llvm::Function *logFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::log, {scalarTy});
    llvm::Function *sqrtFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::sqrt, {scalarTy});
    llvm::Function *powFn = llvm::Intrinsic::getOrInsertDeclaration(
        &mod, llvm::Intrinsic::pow, {scalarTy});
    auto tanhFn = get_math_function(mod, ctx, scalarTy, "tanh", "tanhf");
    auto cbrtFn = get_math_function(mod, ctx, scalarTy, "cbrt", "cbrtf");

    auto loadPrimal = [&](std::size_t idx) -> llvm::Value * {
      llvm::Value *ptr =
          builder.CreateGEP(scalarTy, primalsBase, builder.getInt64(idx));
      return builder.CreateLoad(scalarTy, ptr);
    };

    // Determine which nodes are referenced as operands by subsequent nodes.
    // Nodes not referenced as operands by any child node are roots/outputs
    // that may have been seeded externally in adjBase.
    std::vector<bool> is_operand(num_nodes, false);
    for (std::size_t op_i = 0; op_i < tape.operands_.size(); ++op_i) {
      const std::size_t idx = tape.operands_[op_i];
      if (idx < num_nodes) {
        is_operand[idx] = true;
      }
    }

    llvm::Value *zeroConst = llvm::ConstantFP::get(scalarTy, 0.0);

    // Maintain adjoint accumulators purely as SSA values in LLVM registers.
    std::vector<llvm::Value *> adjVal(num_nodes, nullptr);

    auto getAdj = [&](std::size_t idx) -> llvm::Value * {
      if (adjVal[idx] != nullptr) {
        return adjVal[idx];
      }
      // If node is not consumed as an operand by any downstream node, or is
      // explicitly an output (e.g. COPY), it carries an external seed from
      // adjBase.
      const detail::OpCode op = tape.ops_[idx];
      if (op != detail::OpCode::CONSTANT &&
          (!is_operand[idx] || op == detail::OpCode::COPY)) {
        llvm::Value *ptr =
            builder.CreateGEP(scalarTy, adjBase, builder.getInt64(idx));
        adjVal[idx] = builder.CreateLoad(scalarTy, ptr);
      } else {
        adjVal[idx] = zeroConst;
      }
      return adjVal[idx];
    };

    auto addAdj = [&](std::size_t idx, llvm::Value *delta) {
      if (adjVal[idx] == nullptr) {
        const detail::OpCode op = tape.ops_[idx];
        if (op != detail::OpCode::CONSTANT &&
            (!is_operand[idx] || op == detail::OpCode::COPY)) {
          llvm::Value *ptr =
              builder.CreateGEP(scalarTy, adjBase, builder.getInt64(idx));
          llvm::Value *seed = builder.CreateLoad(scalarTy, ptr);
          adjVal[idx] = builder.CreateFAdd(seed, delta);
        } else {
          adjVal[idx] = delta;
        }
      } else {
        adjVal[idx] = builder.CreateFAdd(adjVal[idx], delta);
      }
    };

    std::size_t arg_idx = tape.operands_.size();

    for (std::size_t i = num_nodes; i-- > 0;) {
      const detail::OpCode op = tape.ops_[i];
      if (op == detail::OpCode::CONSTANT || op == detail::OpCode::LEAF) {
        continue;
      }

      llvm::Value *seed = getAdj(i);

      switch (op) {
        case detail::OpCode::CONSTANT:
        case detail::OpCode::LEAF:
          break;

        case detail::OpCode::COPY: {
          const tape_index_t p = tape.operands_[--arg_idx];
          addAdj(p, seed);
          break;
        }

        case detail::OpCode::SIN: {
          const tape_index_t p = tape.operands_[--arg_idx];
          llvm::Value *cosVal = builder.CreateCall(cosFn, {loadPrimal(p)});
          addAdj(p, builder.CreateFMul(cosVal, seed));
          break;
        }

        case detail::OpCode::COS: {
          const tape_index_t p = tape.operands_[--arg_idx];
          llvm::Value *sinVal = builder.CreateCall(sinFn, {loadPrimal(p)});
          llvm::Value *negSin = builder.CreateFNeg(sinVal);
          addAdj(p, builder.CreateFMul(negSin, seed));
          break;
        }

        case detail::OpCode::EXP: {
          const tape_index_t p = tape.operands_[--arg_idx];
          llvm::Value *expVal = builder.CreateCall(expFn, {loadPrimal(p)});
          addAdj(p, builder.CreateFMul(expVal, seed));
          break;
        }

        case detail::OpCode::LOG: {
          const tape_index_t p = tape.operands_[--arg_idx];
          addAdj(p, builder.CreateFDiv(seed, loadPrimal(p)));
          break;
        }

        case detail::OpCode::LOG10: {
          const tape_index_t p = tape.operands_[--arg_idx];
          const T ln10 = std::log(T(10));
          llvm::Value *ln10Val =
              llvm::ConstantFP::get(scalarTy, static_cast<double>(ln10));
          llvm::Value *denom = builder.CreateFMul(loadPrimal(p), ln10Val);
          addAdj(p, builder.CreateFDiv(seed, denom));
          break;
        }

        case detail::OpCode::TANH: {
          const tape_index_t p = tape.operands_[--arg_idx];
          llvm::Value *t = builder.CreateCall(tanhFn, {loadPrimal(p)});
          llvm::Value *t2 = builder.CreateFMul(t, t);
          llvm::Value *one = llvm::ConstantFP::get(scalarTy, 1.0);
          llvm::Value *diff = builder.CreateFSub(one, t2);
          addAdj(p, builder.CreateFMul(diff, seed));
          break;
        }

        case detail::OpCode::TAN: {
          const tape_index_t p = tape.operands_[--arg_idx];
          llvm::Value *c = builder.CreateCall(cosFn, {loadPrimal(p)});
          llvm::Value *c2 = builder.CreateFMul(c, c);
          addAdj(p, builder.CreateFDiv(seed, c2));
          break;
        }

        case detail::OpCode::ATAN: {
          const tape_index_t p = tape.operands_[--arg_idx];
          llvm::Value *x = loadPrimal(p);
          llvm::Value *x2 = builder.CreateFMul(x, x);
          llvm::Value *one = llvm::ConstantFP::get(scalarTy, 1.0);
          llvm::Value *denom = builder.CreateFAdd(one, x2);
          addAdj(p, builder.CreateFDiv(seed, denom));
          break;
        }

        case detail::OpCode::ABS: {
          const tape_index_t p = tape.operands_[--arg_idx];
          llvm::Value *a = loadPrimal(p);
          llvm::Value *zero = llvm::ConstantFP::get(scalarTy, 0.0);
          llvm::Value *one = llvm::ConstantFP::get(scalarTy, 1.0);
          llvm::Value *neg_one = llvm::ConstantFP::get(scalarTy, -1.0);

          llvm::Value *gt = builder.CreateFCmpOGT(a, zero);
          llvm::Value *lt = builder.CreateFCmpOLT(a, zero);
          llvm::Value *sel_neg = builder.CreateSelect(lt, neg_one, zero);
          llvm::Value *sign = builder.CreateSelect(gt, one, sel_neg);
          addAdj(p, builder.CreateFMul(sign, seed));
          break;
        }

        case detail::OpCode::SQRT: {
          const tape_index_t p = tape.operands_[--arg_idx];
          llvm::Value *sqrtVal = builder.CreateCall(sqrtFn, {loadPrimal(p)});
          llvm::Value *half = llvm::ConstantFP::get(scalarTy, 0.5);
          llvm::Value *deriv = builder.CreateFDiv(half, sqrtVal);
          addAdj(p, builder.CreateFMul(deriv, seed));
          break;
        }

        case detail::OpCode::QBRT: {
          const tape_index_t p = tape.operands_[--arg_idx];
          llvm::Value *c = builder.CreateCall(cbrtFn, {loadPrimal(p)});
          llvm::Value *c2 = builder.CreateFMul(c, c);
          llvm::Value *three = llvm::ConstantFP::get(scalarTy, 3.0);
          llvm::Value *denom = builder.CreateFMul(three, c2);
          addAdj(p, builder.CreateFDiv(seed, denom));
          break;
        }

        case detail::OpCode::NEG: {
          const tape_index_t p = tape.operands_[--arg_idx];
          addAdj(p, builder.CreateFNeg(seed));
          break;
        }

        case detail::OpCode::ADD: {
          const tape_index_t rhs = tape.operands_[--arg_idx];
          const tape_index_t lhs = tape.operands_[--arg_idx];
          addAdj(lhs, seed);
          addAdj(rhs, seed);
          break;
        }

        case detail::OpCode::SUB: {
          const tape_index_t rhs = tape.operands_[--arg_idx];
          const tape_index_t lhs = tape.operands_[--arg_idx];
          addAdj(lhs, seed);
          addAdj(rhs, builder.CreateFNeg(seed));
          break;
        }

        case detail::OpCode::MUL: {
          const tape_index_t rhs = tape.operands_[--arg_idx];
          const tape_index_t lhs = tape.operands_[--arg_idx];
          addAdj(lhs, builder.CreateFMul(loadPrimal(rhs), seed));
          addAdj(rhs, builder.CreateFMul(loadPrimal(lhs), seed));
          break;
        }

        case detail::OpCode::DIV: {
          const tape_index_t rhs = tape.operands_[--arg_idx];
          const tape_index_t lhs = tape.operands_[--arg_idx];
          llvm::Value *one = llvm::ConstantFP::get(scalarTy, 1.0);
          llvm::Value *inv_rhs = builder.CreateFDiv(one, loadPrimal(rhs));
          addAdj(lhs, builder.CreateFMul(inv_rhs, seed));
          llvm::Value *prim_i = loadPrimal(i);
          llvm::Value *adj_rhs_term =
              builder.CreateFMul(builder.CreateFMul(prim_i, inv_rhs), seed);
          addAdj(rhs, builder.CreateFNeg(adj_rhs_term));
          break;
        }

        case detail::OpCode::MIN: {
          const tape_index_t rhs = tape.operands_[--arg_idx];
          const tape_index_t lhs = tape.operands_[--arg_idx];
          llvm::Value *pLhs = loadPrimal(lhs);
          llvm::Value *pRhs = loadPrimal(rhs);
          llvm::Value *zero = llvm::ConstantFP::get(scalarTy, 0.0);

          llvm::Value *cmpL = builder.CreateFCmpOLT(pLhs, pRhs);
          llvm::Value *deltaL = builder.CreateSelect(cmpL, seed, zero);
          addAdj(lhs, deltaL);

          llvm::Value *cmpR = builder.CreateFCmpOLT(pRhs, pLhs);
          llvm::Value *deltaR = builder.CreateSelect(cmpR, seed, zero);
          addAdj(rhs, deltaR);
          break;
        }

        case detail::OpCode::MAX: {
          const tape_index_t rhs = tape.operands_[--arg_idx];
          const tape_index_t lhs = tape.operands_[--arg_idx];
          llvm::Value *pLhs = loadPrimal(lhs);
          llvm::Value *pRhs = loadPrimal(rhs);
          llvm::Value *zero = llvm::ConstantFP::get(scalarTy, 0.0);

          llvm::Value *cmpL = builder.CreateFCmpOGT(pLhs, pRhs);
          llvm::Value *deltaL = builder.CreateSelect(cmpL, seed, zero);
          addAdj(lhs, deltaL);

          llvm::Value *cmpR = builder.CreateFCmpOGT(pRhs, pLhs);
          llvm::Value *deltaR = builder.CreateSelect(cmpR, seed, zero);
          addAdj(rhs, deltaR);
          break;
        }

        case detail::OpCode::POW: {
          const tape_index_t rhs = tape.operands_[--arg_idx];
          const tape_index_t lhs = tape.operands_[--arg_idx];
          llvm::Value *a = loadPrimal(lhs);
          llvm::Value *b = loadPrimal(rhs);

          llvm::Value *one = llvm::ConstantFP::get(scalarTy, 1.0);
          llvm::Value *b_minus_1 = builder.CreateFSub(b, one);

          llvm::Value *a_pow_bm1 = builder.CreateCall(powFn, {a, b_minus_1});
          llvm::Value *deriv_a = builder.CreateFMul(b, a_pow_bm1);
          addAdj(lhs, builder.CreateFMul(deriv_a, seed));

          llvm::Value *log_a = builder.CreateCall(logFn, {a});
          llvm::Value *deriv_b = builder.CreateFMul(loadPrimal(i), log_a);
          addAdj(rhs, builder.CreateFMul(deriv_b, seed));
          break;
        }

        case detail::OpCode::CLAMP: {
          const tape_index_t hi = tape.operands_[--arg_idx];
          const tape_index_t lo = tape.operands_[--arg_idx];
          const tape_index_t x = tape.operands_[--arg_idx];
          llvm::Value *xVal = loadPrimal(x);
          llvm::Value *loVal = loadPrimal(lo);
          llvm::Value *hiVal = loadPrimal(hi);
          llvm::Value *minXHi = builder.CreateSelect(
              builder.CreateFCmpOLT(hiVal, xVal), hiVal, xVal);
          llvm::Value *zero = llvm::ConstantFP::get(scalarTy, 0.0);
          llvm::Value *firstActive =
              builder.CreateAnd(builder.CreateFCmpOGT(minXHi, loVal),
                                builder.CreateFCmpOLT(xVal, hiVal));
          llvm::Value *secondActive = builder.CreateFCmpOGT(loVal, minXHi);
          llvm::Value *thirdActive =
              builder.CreateAnd(builder.CreateFCmpOGT(minXHi, loVal),
                                builder.CreateFCmpOGT(xVal, hiVal));
          addAdj(x, builder.CreateSelect(firstActive, seed, zero));
          addAdj(lo, builder.CreateSelect(secondActive, seed, zero));
          addAdj(hi, builder.CreateSelect(thirdActive, seed, zero));
          break;
        }
      }
    }

    // Write back only the final accumulated gradients for LEAF (input) nodes to
    // adjBase.
    for (std::size_t i = 0; i < num_nodes; ++i) {
      if (tape.ops_[i] == detail::OpCode::LEAF) {
        llvm::Value *finalVal = adjVal[i] ? adjVal[i] : zeroConst;
        llvm::Value *ptr =
            builder.CreateGEP(scalarTy, adjBase, builder.getInt64(i));
        builder.CreateStore(finalVal, ptr);
      }
    }

    builder.CreateRetVoid();
  }
};

}  // namespace jit
}  // namespace adventure

#endif  // ADVENTURE_ENABLE_LLVM_JIT
