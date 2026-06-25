//===- Utils.h - Function and method used by axi4mlir passes ----*- C++ -*-===//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_CONVERSION_LINALGTOAXI4MLIR_UTILS_H_
#define MLIR_CONVERSION_LINALGTOAXI4MLIR_UTILS_H_

#include "mlir/IR/PatternMatch.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include <optional>

namespace mlir {
class MLIRContext;
class Pass;
class RewritePatternSet;
class PatternRewriter;
class ModuleOp;

struct AccelTransformationOptions {
  /// Accelerator Tile Size information
  unsigned accelSize = 1;
  ArrayRef<unsigned> accelSizes;

  /// DMA Information
  unsigned dmaAddress = 0;
  unsigned dmaInputAddress = 0;
  unsigned dmaInputBufferSize = 100000;
  unsigned dmaOutputAddress = 100000;
  unsigned dmaOutputBufferSize = 100000;

  /// Flow information

  /// IDs of opcodes that should be accumulated on the CPU
  ArrayRef<unsigned> accOnCpu;
  bool flowCpuAcc = false;
  unsigned numberOfCaches = false;
  ArrayRef<unsigned> cacheSizes;
  ArrayRef<unsigned> tileSizes;
  unsigned elementSize = false;
  ArrayRef<unsigned> loopPermutation;

  /// Anchor
  std::string anchorFuncName;
  std::string anchorOpName;
  std::string anchorFilterName;

  /// Opcode information
  std::string opcodeMap;
  std::string initFlow;
  std::string opcodeFlow;

public:
  /// Utility to print members of the struct
  void dump() const;
};

namespace linalg {

struct LinalgTransformationFilter {
  using FilterFunction = std::function<LogicalResult(Operation *)>;

  explicit LinalgTransformationFilter(
      ArrayRef<StringAttr> matchDisjunction = {},
      std::optional<StringAttr> replacement = std::nullopt);

  explicit LinalgTransformationFilter(
      const FilterFunction &f, ArrayRef<StringAttr> matchDisjunction = {},
      std::optional<StringAttr> replacement = std::nullopt);

  LinalgTransformationFilter(LinalgTransformationFilter &&) = default;
  LinalgTransformationFilter(const LinalgTransformationFilter &) = default;
  LogicalResult checkAndNotify(PatternRewriter &rewriter, Operation *op) const;
  void replaceLinalgTransformationFilter(PatternRewriter &rewriter,
                                         Operation *op) const;
  bool hasReplacementFilter(Operation *op) const;

  LinalgTransformationFilter &addFilter(const FilterFunction &f) {
    if (f)
      filters.push_back(f);
    return *this;
  }

  template <typename... OpTypes>
  LinalgTransformationFilter &addOpFilter() {
    return addFilter(
        [](Operation *op) { return success(isa<OpTypes...>(op)); });
  }

  LinalgTransformationFilter &addOpNameFilter(StringRef opName) {
    return addFilter([opName](Operation *op) {
      return success(op->getName().getStringRef() == opName);
    });
  }

  LinalgTransformationFilter &setMatchByDefault() {
    matchByDefault = true;
    return *this;
  }

private:
  SmallVector<FilterFunction> filters;
  SmallVector<StringAttr> matchDisjunction;
  std::optional<StringAttr> replacement;
  bool matchByDefault = false;
};

// Filtered version of LinalgGeneralizationPattern
struct FilteredLinalgGeneralizationPattern
    : public OpInterfaceRewritePattern<LinalgOp> {
  FilteredLinalgGeneralizationPattern(
      MLIRContext *context, LinalgTransformationFilter f,
      PatternBenefit benefit = 1)
      : OpInterfaceRewritePattern<LinalgOp>(context, benefit),
        filter(std::move(f)) {}

  LogicalResult matchAndRewrite(LinalgOp op,
                                PatternRewriter &rewriter) const override;

private:
  LinalgTransformationFilter filter;
};

// Custom LinalgTilingPattern using LinalgTransformationFilter
struct LinalgTilingPattern : public OpInterfaceRewritePattern<LinalgOp> {
  LinalgTilingPattern(
      MLIRContext *context, LinalgTilingOptions options,
      LinalgTransformationFilter f = LinalgTransformationFilter(),
      PatternBenefit benefit = 1)
      : OpInterfaceRewritePattern<LinalgOp>(context, benefit),
        filter(std::move(f)), options(std::move(options)) {}

  LinalgTilingPattern(
      StringRef opName, MLIRContext *context, LinalgTilingOptions options,
      LinalgTransformationFilter f = LinalgTransformationFilter(),
      PatternBenefit benefit = 1)
      : OpInterfaceRewritePattern<LinalgOp>(context, benefit),
        filter(f.addOpNameFilter(opName)), options(std::move(options)) {}

  LogicalResult matchAndRewrite(LinalgOp op,
                                PatternRewriter &rewriter) const override;

private:
  LinalgTransformationFilter filter;
  LinalgTilingOptions options;
};

// Custom GenericOpInterchangePattern using LinalgTransformationFilter
struct GenericOpInterchangePattern : public OpRewritePattern<GenericOp> {
  GenericOpInterchangePattern(
      MLIRContext *context, ArrayRef<unsigned> interchangeVector,
      LinalgTransformationFilter f, PatternBenefit benefit = 1)
      : OpRewritePattern<GenericOp>(context, benefit), filter(std::move(f)),
        interchangeVector(interchangeVector.begin(), interchangeVector.end()) {}

  LogicalResult matchAndRewrite(GenericOp genericOp,
                                PatternRewriter &rewriter) const override;

private:
  LinalgTransformationFilter filter;
  SmallVector<unsigned, 4> interchangeVector;
};

} // namespace linalg

/// Apply tiling patterns to matmul operations with the correct attribute
void applyPatterns(func::FuncOp funcOp, const AccelTransformationOptions &options);

/// Populates patterns that implement a FSM of modifications.
/// Changhing the kLinalgTransformMarker
/// GENERALIZE -> INTERCHANGE -> MEM(TILE) L3(TILE) -> L2(TILE) -> L1(TILE) ->
/// ACCEL
void populateCommonLinalgTransformationPatterns(
    RewritePatternSet &patterns, const AccelTransformationOptions &options);

} // namespace mlir

#endif // MLIR_CONVERSION_LINALGTOAXI4MLIR_UTILS_H_
