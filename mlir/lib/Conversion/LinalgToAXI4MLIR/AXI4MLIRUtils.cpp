//===- AXI4MLIRUtils.cpp - Shared functions during conversions --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/LinalgToAXI4MLIR/AXI4MLIRUtils.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

using namespace mlir;
using namespace mlir::linalg;

const StringLiteral kLinalgTransformMarker = "__internal_linalg_transform__";

// Implement LinalgTransformationFilter
mlir::linalg::LinalgTransformationFilter::LinalgTransformationFilter(
    ArrayRef<StringAttr> matchDisjunction, std::optional<StringAttr> replacement)
    : matchDisjunction(matchDisjunction.begin(), matchDisjunction.end()),
      replacement(replacement), matchByDefault(false) {}

mlir::linalg::LinalgTransformationFilter::LinalgTransformationFilter(
    const FilterFunction &f, ArrayRef<StringAttr> matchDisjunction,
    std::optional<StringAttr> replacement)
    : filters(1, f),
      matchDisjunction(matchDisjunction.begin(), matchDisjunction.end()),
      replacement(replacement), matchByDefault(false) {}

LogicalResult mlir::linalg::LinalgTransformationFilter::checkAndNotify(
    PatternRewriter &rewriter, Operation *op) const {
  if (llvm::any_of(filters,
                   [&](const FilterFunction &f) { return failed(f(op)); }))
    return failure();

  auto attr = op->getAttrOfType<StringAttr>(kLinalgTransformMarker);

  if (!attr) {
    if (matchByDefault)
      return success();
    return rewriter.notifyMatchFailure(
        op, "does not have the Linalg transform marker");
  }

  if (matchDisjunction.empty())
    return success();

  for (auto filter : matchDisjunction)
    if (attr == filter)
      return success();

  return rewriter.notifyMatchFailure(
      op, "does not have any filter from disjunction");
}

void mlir::linalg::LinalgTransformationFilter::
    replaceLinalgTransformationFilter(PatternRewriter &rewriter,
                                      Operation *op) const {
  if (replacement)
    op->setAttr(kLinalgTransformMarker, replacement.value());
  else
    op->removeAttr(kLinalgTransformMarker);
}

bool mlir::linalg::LinalgTransformationFilter::hasReplacementFilter(
    Operation *op) const {
  if (!replacement)
    return false;
  auto attr = op->getAttrOfType<StringAttr>(kLinalgTransformMarker);
  return attr && attr == replacement.value();
}

// Implement FilteredLinalgGeneralizationPattern
LogicalResult mlir::linalg::FilteredLinalgGeneralizationPattern::matchAndRewrite(
    LinalgOp op, PatternRewriter &rewriter) const {
  if (failed(filter.checkAndNotify(rewriter, op)))
    return failure();
  FailureOr<GenericOp> genericOp = generalizeNamedOp(rewriter, op);
  if (failed(genericOp))
    return failure();
  filter.replaceLinalgTransformationFilter(rewriter, *genericOp);
  return success();
}

// Implement LinalgTilingPattern
LogicalResult mlir::linalg::LinalgTilingPattern::matchAndRewrite(
    LinalgOp op, PatternRewriter &rewriter) const {
  if (failed(filter.checkAndNotify(rewriter, op)))
    return failure();

  FailureOr<TiledLinalgOp> res = tileLinalgOp(rewriter, op, options);
  if (failed(res))
    return failure();

  // Clear filter to stop recursive pattern application.
  // This must be done here to properly propagate to peeling branches.
  filter.replaceLinalgTransformationFilter(rewriter, res->op);

  if (res->tensorResults.empty())
    rewriter.eraseOp(op);
  else
    rewriter.replaceOp(op, res->tensorResults);

  return success();
}

// Implement GenericOpInterchangePattern
LogicalResult mlir::linalg::GenericOpInterchangePattern::matchAndRewrite(
    GenericOp genericOp, PatternRewriter &rewriter) const {
  if (failed(filter.checkAndNotify(rewriter, genericOp)))
    return failure();

  FailureOr<GenericOp> transformedOp =
      interchangeGenericOp(rewriter, genericOp, interchangeVector);
  if (failed(transformedOp))
    return failure();

  filter.replaceLinalgTransformationFilter(rewriter, *transformedOp);
  return success();
}

struct LinalgOpChangeFilterPattern
    : public OpInterfaceRewritePattern<LinalgOp> {
  LinalgOpChangeFilterPattern(
      MLIRContext *context,
      LinalgTransformationFilter f = LinalgTransformationFilter(),
      PatternBenefit benefit = 1)
      : OpInterfaceRewritePattern<LinalgOp>(context, benefit),
        filter(std::move(f)) {}

  LinalgOpChangeFilterPattern(
      StringRef opName, MLIRContext *context,
      LinalgTransformationFilter f = LinalgTransformationFilter(),
      PatternBenefit benefit = 1)
      : OpInterfaceRewritePattern<LinalgOp>(context, benefit),
        filter(f.addOpNameFilter(opName)) {}

  LogicalResult matchAndRewrite(LinalgOp op,
                                PatternRewriter &rewriter) const override {
    if (failed(filter.checkAndNotify(rewriter, op)))
      return failure();
    rewriter.modifyOpInPlace(op, [&]() {
      filter.replaceLinalgTransformationFilter(rewriter, op);
    });
    return success();
  }

private:
  /// LinalgTransformMarker handles special attribute manipulations.
  LinalgTransformationFilter filter;
};

static void addTilingPatternToSet(RewritePatternSet &patterns, MLIRContext *ctx,
                                  const StringRef &srcAttrName,
                                  const StringRef &dstAttrName,
                                  const SmallVector<unsigned> &tileSizes) {

  // create SmallVector of int64_t from tileSizes
  SmallVector<int64_t, 4> tileSizesInt64;
  for (auto ts : tileSizes) {
    tileSizesInt64.push_back(ts);
  }
  // create a ArrayRef<int64_t> from tileSizes
  ArrayRef<int64_t> tileSizesRef(tileSizesInt64);

  patterns.add<LinalgTilingPattern>(
      GenericOp::getOperationName(), ctx,
      LinalgTilingOptions().setTileSizes(tileSizesRef),
      LinalgTransformationFilter(StringAttr::get(ctx, srcAttrName),
                                 StringAttr::get(ctx, dstAttrName)));
}

static void addTilingPatternToSet(RewritePatternSet &patterns, MLIRContext *ctx,
                                  const StringRef &srcAttrName,
                                  const StringRef &dstAttrName,
                                  const unsigned &tsd0, const unsigned &tsd1,
                                  const unsigned &tsd2) {
  addTilingPatternToSet(patterns, ctx, srcAttrName, dstAttrName,
                        SmallVector<unsigned>{tsd0, tsd1, tsd2});
}

void mlir::populateCommonLinalgTransformationPatterns(
    RewritePatternSet &patterns, const AccelTransformationOptions &options) {
  MLIRContext *ctx = patterns.getContext();

  // Triggers on operations with kLinagTransformMarker set to "GENERALIZE"
  patterns.add<FilteredLinalgGeneralizationPattern>(
      ctx, LinalgTransformationFilter(StringAttr::get(ctx, "GENERALIZE"),
                                      StringAttr::get(ctx, "ANNOTATE")));

  // ANNOTATE to INTERCHANGE is performed by custom pattern

  // Perform loop interchange with GenericOpInterchangePattern
  // This only correctly interchanges loops for GenericOps, thus
  // generalization must be done prior to this step.
  if (options.loopPermutation.size() > 0) {
    patterns.add<GenericOpInterchangePattern>(
        ctx, options.loopPermutation,
        LinalgTransformationFilter(StringAttr::get(ctx, "INTERCHANGE"),
                                   StringAttr::get(ctx, "MEM")));
  } else {
    // Simply add a pattern to change the attribute
    patterns.add<LinalgOpChangeFilterPattern>(
        GenericOp::getOperationName(), ctx,
        LinalgTransformationFilter(StringAttr::get(ctx, "INTERCHANGE"),
                                   StringAttr::get(ctx, "MEM")));
  }

  if (options.tileSizes.size() > 0) {
    unsigned tileIdx = 0;

    if (options.numberOfCaches == 3) {
      addTilingPatternToSet(
          patterns, ctx, "MEM", "L3", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;

      addTilingPatternToSet(
          patterns, ctx, "L3", "L2", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;

      addTilingPatternToSet(
          patterns, ctx, "L2", "L1", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;
    }

    if (options.numberOfCaches == 2) {
      addTilingPatternToSet(
          patterns, ctx, "MEM", "L2", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;

      addTilingPatternToSet(
          patterns, ctx, "L2", "L1", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;
    }

    if (options.numberOfCaches == 1) {
      addTilingPatternToSet(
          patterns, ctx, "MEM", "L1", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;
    }

  } else {
    // No tile sizes provided: simply add a pattern to change the attribute
    patterns.add<LinalgOpChangeFilterPattern>(
        GenericOp::getOperationName(), ctx,
        LinalgTransformationFilter(StringAttr::get(ctx, "MEM"),
                                   StringAttr::get(ctx, "L1")));
  }

  // At this point relevant operations will have the L1 marker
  // Only accelerator tiling is missing
  if (options.accelSizes.size() > 0) {
    // TODO: Pass in the accel sizes as an ArrayRef
    assert(options.accelSizes.size() == 3 && "please provide 3 tile sizes");

    patterns.add<LinalgTilingPattern>(
        GenericOp::getOperationName(), ctx,
        LinalgTilingOptions().setTileSizes({options.accelSizes[0],
                                            options.accelSizes[1],
                                            options.accelSizes[2]}),
        LinalgTransformationFilter(StringAttr::get(ctx, "L1"),
                                   StringAttr::get(ctx, "GENACCEL")));
  } else {
    if (options.accelSize > 1) {
      patterns.add<LinalgTilingPattern>(
          GenericOp::getOperationName(), ctx,
          LinalgTilingOptions().setTileSizes(
              {options.accelSize, options.accelSize, options.accelSize}),
          LinalgTransformationFilter(StringAttr::get(ctx, "L1"),
                                     StringAttr::get(ctx, "GENACCEL")));

    } else {
      patterns.add<LinalgTilingPattern>(
          GenericOp::getOperationName(), ctx,
          LinalgTilingOptions().setTileSizes({4, 4, 4}),
          LinalgTransformationFilter(StringAttr::get(ctx, "L1"),
                                     StringAttr::get(ctx, "GENACCEL")));
    }
  }
}

/// Apply tiling patterns to GenericOps with the correct attribute
void mlir::applyPatterns(func::FuncOp funcOp,
                         const AccelTransformationOptions &options) {
  MLIRContext *ctx = funcOp.getContext();
  RewritePatternSet patterns(ctx);

  // Triggers on operations with kLinagTransformMarker set to "GENERALIZE"
  patterns.add<FilteredLinalgGeneralizationPattern>(
      ctx, LinalgTransformationFilter(StringAttr::get(ctx, "GENERALIZE"),
                                      StringAttr::get(ctx, "INTERCHANGE")));

  // Perform loop interchange with GenericOpInterchangePattern
  // This only correctly interchanges loops for GenericOps, thus
  // generalization must be done prior to this step.
  if (options.loopPermutation.size() > 0) {
    patterns.add<GenericOpInterchangePattern>(
        ctx, options.loopPermutation,
        LinalgTransformationFilter(StringAttr::get(ctx, "INTERCHANGE"),
                                   StringAttr::get(ctx, "MEM")));
  } else {
    // add pattern to change attribute
    patterns.add<LinalgOpChangeFilterPattern>(
        GenericOp::getOperationName(), ctx,
        LinalgTransformationFilter(StringAttr::get(ctx, "INTERCHANGE"),
                                   StringAttr::get(ctx, "MEM")));
  }

  if (options.tileSizes.size() > 0) {
    unsigned tileIdx = 0;

    if (options.numberOfCaches == 3) {
      addTilingPatternToSet(
          patterns, ctx, "MEM", "L3", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;

      addTilingPatternToSet(
          patterns, ctx, "L3", "L2", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;

      addTilingPatternToSet(
          patterns, ctx, "L2", "L1", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;
    }

    if (options.numberOfCaches == 2) {
      addTilingPatternToSet(
          patterns, ctx, "MEM", "L2", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;

      addTilingPatternToSet(
          patterns, ctx, "L2", "L1", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;
    }

    if (options.numberOfCaches == 1) {
      addTilingPatternToSet(
          patterns, ctx, "MEM", "L1", options.tileSizes[tileIdx + 0],
          options.tileSizes[tileIdx + 1], options.tileSizes[tileIdx + 2]);
      tileIdx += 3;
    }

  } else {
    // If no tile sizes were selected
    addTilingPatternToSet(patterns, ctx, "MEM", "L1", 4096, 4096, 4096);
  }

  // At this point relevant operations will have the L1 marker
  // Only accelerator tiling is missing
  if (options.accelSize > 1) {
    patterns.add<LinalgTilingPattern>(
        GenericOp::getOperationName(), ctx,
        LinalgTilingOptions().setTileSizes(
            {options.accelSize, options.accelSize, options.accelSize}),
        LinalgTransformationFilter(StringAttr::get(ctx, "L1"),
                                   StringAttr::get(ctx, "GENACCEL")));

  } else {
    patterns.add<LinalgTilingPattern>(
        GenericOp::getOperationName(), ctx,
        LinalgTilingOptions().setTileSizes({4, 4, 4}),
        LinalgTransformationFilter(StringAttr::get(ctx, "L1"),
                                   StringAttr::get(ctx, "GENACCEL")));
  }

  (void)applyPatternsGreedily(funcOp, std::move(patterns));
}

void AccelTransformationOptions::dump() const {
  llvm::errs() << "accelSize: " << accelSize << "\n"
               << "dmaAddress\t\t " << dmaAddress << "\n"
               << "dmaInputAddress\t\t " << dmaInputAddress << "\n"
               << "dmaInputBufferSize\t " << dmaInputBufferSize << "\n"
               << "dmaOutputAddress\t " << dmaOutputAddress << "\n"
               << "dmaOutputBufferSize\t " << dmaOutputBufferSize << "\n"
               << "flowCpuAcc\t\t " << flowCpuAcc << "\n"
               << "numberOfCaches\t\t " << numberOfCaches
               << "\n"
               // << "cacheSizes\t\t " << cacheSizes << "\n"
               // << "tileSizes\t\t " << tileSizes << "\n"
               << "elementSize\t\t " << elementSize
               << "\n"
               // << "loopPermutation\t\t " << loopPermutation << "\n"
               << "anchorFuncName\t\t " << anchorFuncName << "\n"
               << "anchorOpName\t\t " << anchorOpName << "\n"
               << "opcodeMap\t\t " << opcodeMap << "\n"
               << "initFlow\t\t " << initFlow << "\n"
               << "opcodeFlow\t\t " << opcodeFlow << "\n";
}