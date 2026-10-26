//===-- ReductionLoopExposure.cpp -------------------------------*- c++ -*-===//
//
// Part of the Dataflow Scheduler project.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// ReductionLoopExposure: expose the reduction dimension(s) of a linalg.generic
// inside a ktdf.pipeline as explicit scf.for loops with a loop-carry
// accumulator tensor.
//
// Algorithm:
//   1. Walk the module for any ktdf.stage containing a linalg.generic with
//      a reduction iterator — this is the compute stage.
//   2. Collect reduction_dims[], their per-dimension sizes dim_sizes[] (loop
//      ranges), and input_dims[], the dim of the first input each one indexes,
//      leaving out the SIMD dims: those of the trailing input axes that
//      hold one SIMD vector (as many elements as the default compute unit
//      has vector lanes).
//      The input is sliced along input_dims[], which differ from
//      reduction_dims[] unless its indexing map is the identity.
//      The total shrink factor R = product(dim_sizes[]).
//   3. Get the parent ktdf.pipeline of the compute stage.
//   4. Find the load stage via StageFactory::findLoadStage (upstream of
//      compute via depends_in/depends_out token chain).  Identify the
//      FIFO-dest data_transfer that feeds linalg.generic ins() — its
//      destination is fifo_in.
//   5. Shrink only fifo_in in ktdf.private (divide its element count by R).
//      Patch the corresponding fifo.allocate inside the private body to match.
//   6. Patch every data_transfer inside the pipeline whose source or
//      destination is a shrunken FIFO: divide its static sizes by R.
//   7. For every stage in the pipeline, wrap its entire body in one nested
//      scf.for loop per reduction dimension:
//        scf.for %r0 = 0 to dim_sizes[0] step 1
//          scf.for %r1 = 0 to dim_sizes[1] step 1
//            ...
//   8. For the compute stage specifically:
//      - the accumulator init (explicit arith.constant, else tensor.empty) is
//        emitted before the outermost loop.
//      - Each loop level carries the accumulator as iter_args; the value
//        threads down to the innermost loop where linalg.generic runs.
//      - When the generic writes to a FIFO directly, write_to_fifo is wrapped
//        in scf.if (all ivs == last) in the innermost loop body.
//      - When the generic feeds downstream ops (e.g. a SIMD reduction
//        after SplitReductionOuterVsSimdDims), uses of the original generic are
//        replaced with the outermost loop results.
//      - The outermost loop is tagged {loop_type = reduction_loop}.
//   9. Find the conditional-store stage via StageFactory::findStoreStage
//      (downstream of compute via depends_out/depends_in token chain).
//      Wrap its data_transfer in scf.if (all ivs == last) inside the
//      innermost already-created scf.for.
//
//===----------------------------------------------------------------------===//

#include <mlir/Dialect/Linalg/IR/LinalgInterfaces.h>

#include <memory>
#include <optional>

#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Dialect/KTDF/Transforms/Passes.h"
#include "dataflow-scheduler/Dialect/KTDF/Transforms/ReductionUtils.h"
#include "dataflow-scheduler/Dialect/KTDF/Utils/Utils.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/DeviceManager.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

#define PASS_NAME "reduction-loop-exposure"
#define DEBUG_TYPE PASS_NAME

using namespace mlir;

namespace mlir::ktdf {
#define GEN_PASS_DEF_REDUCTIONLOOPEXPOSUREPASS
#include "dataflow-scheduler/Dialect/KTDF/Transforms/Passes.h.inc"
}  // namespace mlir::ktdf

static llvm::cl::opt<bool> DisableThisPass(
    "disable-" PASS_NAME,
    llvm::cl::desc("Disable Reduction Loop Exposure pass"),
    llvm::cl::init(false));

namespace {

// ---------------------------------------------------------------------------
// Whether `init`, a reduction generic's init, seeds the exposed loops rather
// than a fresh tensor.empty: a splat arith.constant, or an scf.if --
// reduction-dim-chunking's first-chunk choice -- that yields one or a
// tensor.empty in each branch.
// ---------------------------------------------------------------------------
static bool isReductionInitSeed(Value init) {
  if (ktdf::getReductionInitScalar(init)) return true;
  auto if_op = init.getDefiningOp<scf::IfOp>();
  if (!if_op || if_op.getElseRegion().empty()) return false;
  const unsigned index = cast<OpResult>(init).getResultNumber();
  return ktdf::isSupportedReductionInit(if_op.thenYield().getOperand(index)) &&
         ktdf::isSupportedReductionInit(if_op.elseYield().getOperand(index));
}

// ---------------------------------------------------------------------------
// Carry the result of per-dimension reduction analysis.
// ---------------------------------------------------------------------------
struct ReductionInfo {
  SmallVector<int64_t> reduction_dims;  // indices into iterator-type list
  SmallVector<int64_t> input_dims;  // dim of the data operand each one indexes
  SmallVector<int64_t> dim_sizes;   // size of each reduction dimension
  int64_t reduction_size = 1;       // product of dim_sizes

  // Output-only reduction dims: reduction dims NOT present in the FIFO data
  // operand (e.g. the k-slot axis in a top-k kernel).  These are exposed as
  // inner scf.for loops inside the compute stage rather than FIFO-driven loops.
  SmallVector<int64_t> output_only_reduction_dims;
  SmallVector<int64_t> output_only_dim_sizes;
};

using ktdf::findFifoInOperandIdx;
using ktdf::getFifoInOperand;

// ---------------------------------------------------------------------------
// Fill `info` with the reduction dimensions and sizes derived from
// `generic_op`, excluding the SIMD reduction dimensions so that they are
// left for later handling by the ktdf.opaque wrapping pass.  The SIMD dims are
// the trailing input axes that together hold one SIMD vector, i.e. as many
// input elements as `compute` has vector lanes; they can be several axes.
//
// Sizes are loop ranges, and each FIFO-driven reduction dim is recorded with
// the dim of the data operand (findFifoInOperandIdx: the first input, or the
// FIFO-fed outs() operand when there are no inputs) it indexes: loop dims and
// operand dims only coincide under an identity indexing map.  A reduction dim
// the data operand does not index is recorded as output-only instead.
//
// Returns true on success.  Returns false (and emits a debug message) when:
//   - there is no FIFO data operand,
//   - there are no outer-dim reduction dimensions to expose, or
//   - any qualifying reduction dimension has a dynamic size.
// Fails (and emits an error) when the reduction has more than one input, or
// when the data operand cannot be sliced along the reduction dims because its
// map is not a projected permutation. Also fails (and emits an error) when its
// SIMD dims mix reduction and parallel.
// ---------------------------------------------------------------------------
static FailureOr<bool> collectReductionInfo(linalg::GenericOp generic_op,
                                            ktdf_arch::ExecutionUnitOp compute,
                                            ReductionInfo& info) {
  // FIXME: Current implementation leads to invalid IR when processing
  //        contractions, so skip them for now to allow matmul to pass.
  if (ktdf::isContraction(generic_op)) {
    LDBG() << "ignoring contraction";
    return false;
  }

  FailureOr<SmallVector<unsigned>> simd_dims = ktdf::findReductionSimdDims(
      generic_op, compute,
      [&] { return generic_op.emitError(PASS_NAME) << ": "; });
  if (failed(simd_dims)) return failure();

  std::optional<unsigned> data_idx = findFifoInOperandIdx(generic_op);
  if (!data_idx) {
    LDBG(1) << PASS_NAME ": no FIFO data operand — skipping";
    return false;
  }

  auto iter_types = generic_op.getIteratorTypesArray();
  int64_t num_loops = static_cast<int64_t>(iter_types.size());
  const auto loop_ranges = generic_op.getStaticLoopRanges();
  AffineMap data_map = generic_op.getIndexingMapsArray()[*data_idx];

  // Loop dims indexing the data operand.  A reduction dim that the data does
  // not index (e.g. a top-k slot axis only present on the outs) is not
  // streamed through the FIFO, so it must stay inside the generic.
  SmallVector<bool> in_data(num_loops, false);
  for (AffineExpr expr : data_map.getResults())
    if (auto dim_expr = dyn_cast<AffineDimExpr>(expr))
      in_data[dim_expr.getPosition()] = true;

  // Collect reduction dims to expose as loops, excluding only the SIMD
  // dims.  Size-1 dims are skipped.
  for (int64_t i = 0; i < num_loops; ++i) {
    if (iter_types[i] != utils::IteratorType::reduction)
      continue;
    if (llvm::is_contained(*simd_dims, static_cast<unsigned>(i))) {
      LDBG(1) << PASS_NAME ": skipping SIMD reduction dim " << i;
      continue;
    }

    const int64_t dim_sz = loop_ranges[i];
    if (dim_sz == ShapedType::kDynamic) {
      LDBG(1) << PASS_NAME ": dynamic reduction size not supported — skipping";
      return false;
    }
    if (dim_sz == 1) continue;

    if (!in_data[i]) {
      // Output-only reduction dim (e.g. top-k k-slot axis): expose as an inner
      // loop in the compute stage, not a FIFO-driven outer loop.
      LDBG(1) << PASS_NAME ": output-only reduction dim " << i
              << " (size=" << dim_sz << ") — will expose as inner k-loop";
      info.output_only_reduction_dims.push_back(i);
      info.output_only_dim_sizes.push_back(dim_sz);
      continue;
    }

    // The loop below slices the data operand, along the dim this one indexes.
    if (!data_map.isProjectedPermutation())
      return generic_op.emitError(PASS_NAME)
             << ": the "
             << (*data_idx < generic_op.getNumDpsInputs() ? "first input"
                                                           : "FIFO-fed output")
             << " is not indexed by a projected permutation, so it cannot be "
                "sliced along reduction dim "
             << i;
    auto input_dim = data_map.getResultPosition(
        getAffineDimExpr(static_cast<unsigned>(i), generic_op.getContext()));
    assert(input_dim && "in_data[i] implies dim i indexes the data operand");

    info.reduction_dims.push_back(i);
    info.input_dims.push_back(*input_dim);
    info.dim_sizes.push_back(dim_sz);
    info.reduction_size *= dim_sz;
  }

  if (info.reduction_dims.empty() && info.output_only_reduction_dims.empty()) {
    LDBG(1) << PASS_NAME ": no reduction dims to expose — skipping";
    return false;
  }

  // The rewrite can slice a single data operand: the first input, or, with no
  // inputs, the FIFO-fed outs() operand. With more inputs the others would
  // stay whole while the reduction reads them slice by slice, so the pass
  // rejects the reduction instead of transforming it.
  if (generic_op.getNumDpsInputs() > 1)
    return generic_op.emitError(PASS_NAME)
           << ": a reduction with " << generic_op.getNumDpsInputs()
           << " inputs is not supported; the pass can slice only a single "
              "input";

  // A generic with only output-only dims but no FIFO-driven dims still needs
  // FIFO infrastructure to be present (the pass gates on findFifoInOperandIdx).
  // If there are no FIFO-driven dims the existing rewrite would try to shrink
  // the FIFO by reduction_size=1, which is a no-op, but we still need the
  // output-only loop to be emitted.  Allow that path through.

  LDBG(1) << PASS_NAME ": reduction_dims=[";
  for (size_t i = 0; i < info.reduction_dims.size(); ++i) {
    if (i > 0) LDBG(1) << ", ";
    LDBG(1) << info.reduction_dims[i] << " (size=" << info.dim_sizes[i] << ")";
  }
  LDBG(1) << "] total_reduction_size=" << info.reduction_size;

  return true;
}

// ---------------------------------------------------------------------------
// Collect all linalg.generic ops directly inside `stage` that have outer-dim
// reduction dims to expose (i.e. collectReductionInfo succeeds for them).
//
// Generics whose first input is produced by another linalg.generic are
// chained SIMD ops (e.g. G2 after SplitReductionOuterVsSimdDims) and are
// skipped (their reduction loops should not be exposed).
//
// Fails if collectReductionInfo fails for any of them.
// ---------------------------------------------------------------------------
static LogicalResult collectReductionGenericOps(
    ktdf::StageOp stage, ktdf_arch::ExecutionUnitOp compute,
    SmallVectorImpl<linalg::GenericOp>& result) {
  // PreOrder so we see a nested ktdf.stage before its children, allowing
  // WalkResult::skip() to prevent descent into a different pipeline.
  WalkResult walk =
      stage.getBody()->walk<WalkOrder::PreOrder>([&](Operation* op) {
        if (isa<ktdf::StageOp>(op)) return WalkResult::skip();
        if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
          // Skip chained generics whose input comes from another generic —
          // those are SIMD ops left for a later pass.
          if (!generic.getInputs().empty() &&
              generic.getInputs().front().getDefiningOp<linalg::GenericOp>())
            return WalkResult::advance();
          ReductionInfo info;
          FailureOr<bool> exposable =
              collectReductionInfo(generic, compute, info);
          if (failed(exposable)) return WalkResult::interrupt();
          if (*exposable) result.push_back(generic);
        }
        return WalkResult::advance();
      });
  return failure(walk.wasInterrupted());
}

// ---------------------------------------------------------------------------
// A FIFO has a flat element count, even when its transfer sizes came from a
// multi-dimensional tensor. Use the resized slot's count; dividing each axis
// by the reduction extent would shrink the volume more than once.
// ---------------------------------------------------------------------------
static void patchDataTransferSizes(
    ktdf::PipelineOp pipeline, ktdf::PrivateOp new_priv,
    const llvm::DenseMap<unsigned, ktdf::FifoSlotType>& shrunken_fifo_map,
    MLIRContext* ctx) {
  pipeline->walk([&](ktdf::DataTransferOp xfer) {
    if (xfer.isDestFifo()) {
      auto fifo_res = dyn_cast<OpResult>(xfer.getDestination());
      if (fifo_res && fifo_res.getOwner() == new_priv &&
          shrunken_fifo_map.count(fifo_res.getResultNumber())) {
        if (xfer.getStaticDestSizes()) {
          xfer.setStaticDestSizesAttr(DenseI64ArrayAttr::get(
              ctx, {shrunken_fifo_map.lookup(fifo_res.getResultNumber())
                        .getNumElements()}));
        }
      }
    }
    if (xfer.isSourceFifo()) {
      auto fifo_res = dyn_cast<OpResult>(xfer.getSource());
      if (fifo_res && fifo_res.getOwner() == new_priv &&
          shrunken_fifo_map.count(fifo_res.getResultNumber())) {
        if (xfer.getStaticSourceSizes()) {
          xfer.setStaticSourceSizesAttr(DenseI64ArrayAttr::get(
              ctx, {shrunken_fifo_map.lookup(fifo_res.getResultNumber())
                        .getNumElements()}));
        }
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Build a nested scf.for structure with one loop per entry in `dim_sizes`.
// Returns the innermost loop body's insertion point via `innermost_loop` and
// a vector of all induction variables (outermost first).
//
// All loops are created inside `parent_block` at the current insertion point
// of `rewriter`.  Every loop in the nest is tagged {loop_type =
// reduction_loop}.
// ---------------------------------------------------------------------------
struct NestedForResult {
  scf::ForOp outermost_loop;
  scf::ForOp innermost_loop;
  SmallVector<Value> ivs;  // outermost first
};

NestedForResult buildNestedForLoops(OpBuilder& builder, Location loc,
                                    MLIRContext* context,
                                    ArrayRef<int64_t> dim_sizes, Value start,
                                    Value step, ValueRange iter_args = {}) {
  assert(!dim_sizes.empty() && "need at least one dimension");

  NestedForResult result;
  result.ivs.reserve(dim_sizes.size());

  // Build upper-bound constants for each dimension.
  SmallVector<Value> upper_bounds;
  for (int64_t dim_sz : dim_sizes)
    upper_bounds.push_back(
        arith::ConstantIndexOp::create(builder, loc, dim_sz));

  // We build the loops from outermost to innermost, using the body-builder
  // callback so that each inner loop is created inside the outer loop.
  // Because scf.ForOp::create with a builder callback invokes the callback
  // immediately, we can recurse through the dimensions in one pass.
  //
  // To keep the logic flat (avoid actual C++ recursion), we use a lambda that
  // captures a mutable state and is called iteratively via the builder chain.
  // The outermost loop carries `iter_args`; each nesting level passes the
  // iter_arg through as-is until the innermost level where the user code runs.

  scf::ForOp outermost;
  scf::ForOp innermost;
  SmallVector<Value> collected_ivs;

  // Recursive lambda (std::function for self-reference). As many carries as
  // there are accumulators: a compute reducing a pair -- more than one thing
  // over one input -- carries one of each.
  std::function<SmallVector<Value>(OpBuilder&, Location, size_t,
                                   SmallVector<Value>)>
      build_level = [&](OpBuilder& loop_builder, Location loop_loc,
                        size_t depth,
                        SmallVector<Value> carries) -> SmallVector<Value> {
    bool is_outermost = (depth == 0);
    bool is_innermost = (depth == dim_sizes.size() - 1);

    // Held in a SmallVector so the ValueRange does not point at a temporary.
    SmallVector<Value> level_args_vec =
        is_outermost ? SmallVector<Value>(iter_args.begin(), iter_args.end())
                     : carries;
    ValueRange level_args(level_args_vec);

    auto loop = scf::ForOp::create(
        loop_builder, loop_loc, start, upper_bounds[depth], step, level_args,
        [&](OpBuilder& body_builder, Location body_loc, Value iv,
            ValueRange loop_iter_args) {
          collected_ivs.push_back(iv);
          (void)is_outermost;  // captured for level_args logic above

          SmallVector<Value> inner_carries(loop_iter_args);

          if (is_innermost) {
            // The carries unchanged; the caller replaces this yield.
            scf::YieldOp::create(body_builder, body_loc, inner_carries);
          } else {
            scf::YieldOp::create(
                body_builder, body_loc,
                build_level(body_builder, body_loc, depth + 1, inner_carries));
          }
        });

    loop->setAttr("loop_type", ktdf::LoopTypeAttr::get(
                                   context, ktdf::LoopType::ReductionLoop));
    if (depth == 0) outermost = loop;
    if (is_innermost) innermost = loop;
    return SmallVector<Value>(loop.getResults());
  };

  // The outermost level takes the carries from `iter_args`; what it returns is
  // the loop chain's own results, which the caller reads off the loops instead.
  build_level(builder, loc, 0, SmallVector<Value>(iter_args));

  result.outermost_loop = outermost;
  result.innermost_loop = innermost;
  result.ivs = collected_ivs;

  return result;
}

// ---------------------------------------------------------------------------
// Find the data_transfer in `load_stage` whose FIFO-slot destination feeds the
// linalg.generic inputs in `compute_stage`.  When there is only one FIFO-dest
// transfer the choice is trivial.  When there are several (e.g. a main-input
// transfer and a conditional accumulator transfer) we identify the right one by
// tracing the generic's data operand back to its ReadFromFifoOp and
// matching on the FIFO slot value.
//
// Returns the destination Value of the chosen transfer, or a null Value and
// emits an error on `inner_pipeline` if selection fails.
// ---------------------------------------------------------------------------
Value findFifoInTransfer(ktdf::PipelineOp inner_pipeline,
                         ktdf::StageOp load_stage,
                         linalg::GenericOp generic_op) {
  SmallVector<ktdf::DataTransferOp> fifo_dest_transfers;
  load_stage.getBody()->walk([&](ktdf::DataTransferOp xfer) {
    if (xfer.isDestFifo()) fifo_dest_transfers.push_back(xfer);
  });

  if (fifo_dest_transfers.empty()) {
    inner_pipeline.emitError(PASS_NAME
                             ": no FIFO-dest data_transfer in load stage");
    return {};
  }

  if (fifo_dest_transfers.size() == 1) {
    return fifo_dest_transfers.front().getDestination();
  }

  // Multiple FIFO-dest transfers: identify the one whose destination matches
  // the FIFO slot consumed by linalg.generic ins().
  std::optional<unsigned> data_idx = findFifoInOperandIdx(generic_op);
  if (!data_idx) {
    inner_pipeline.emitError(PASS_NAME
                             ": linalg.generic has no read_from_fifo operand");
    return {};
  }
  Value generic_input = getFifoInOperand(generic_op, *data_idx);

  // The input to linalg.generic must be directly produced by a read_from_fifo.
  auto read_op = generic_input.getDefiningOp<ktdf::ReadFromFifoOp>();
  if (!read_op) {
    inner_pipeline.emitError(
        PASS_NAME
        ": multiple FIFO-dest transfers in load stage and cannot "
        "identify which feeds linalg.generic ins()");
    return {};
  }
  Value input_fifo = read_op.getFifoSlot();

  for (auto xfer : fifo_dest_transfers) {
    if (xfer.getDestination() == input_fifo) {
      return xfer.getDestination();
    }
  }

  inner_pipeline.emitError(
      PASS_NAME ": none of the FIFO-dest transfers feeds linalg.generic ins()");
  return {};
}

// ---------------------------------------------------------------------------
// Build an i1 value that is true only when every iv[i] == last[i].
// ---------------------------------------------------------------------------
Value buildAllLast(OpBuilder& builder, Location loc, ArrayRef<Value> ivs,
                   ArrayRef<Value> last_vals) {
  assert(ivs.size() == last_vals.size());
  Value cond = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                     ivs.front(), last_vals.front());
  for (size_t i = 1; i < ivs.size(); ++i) {
    Value cmp = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                      ivs[i], last_vals[i]);
    cond = arith::AndIOp::create(builder, loc, cond, cmp);
  }
  return cond;
}

// ---------------------------------------------------------------------------
// Main pass struct
// ---------------------------------------------------------------------------
struct ReductionLoopExposurePass
    : public ktdf::impl::ReductionLoopExposurePassBase<
          ReductionLoopExposurePass> {
  using ReductionLoopExposurePassBase<
      ReductionLoopExposurePass>::ReductionLoopExposurePassBase;

  void runOnOperation() override {
    if (DisableThisPass) return;
    LDBG(1) << "========= " PASS_NAME " =========";
    ModuleOp module = getOperation();

    // The SIMD vector size comes from the default compute unit's vector lanes.
    compute_ =
        ktdf::getDefaultComputeUnit(getAnalysis<ktdf_arch::DefaultDevice>());
    if (!compute_) {
      signalPassFailure();
      return;
    }

    if (failed(transformModule(module))) signalPassFailure();
  }

 private:
  // The default compute unit, whose vector lanes give the SIMD vector size.
  ktdf_arch::ExecutionUnitOp compute_;

  // -------------------------------------------------------------------------
  // Collect every (stage, generic) pair where the generic has outer-dim
  // reduction dims to expose, then rewrite each.
  //
  // Post-order walk ensures inner stages are processed before outer ones.
  // This matters because rewriting an outer stage splices its body into new
  // scf.for loops (cloning contents), so any inner generic must already be
  // in its final form before the outer rewrite runs.
  // -------------------------------------------------------------------------
  LogicalResult transformModule(ModuleOp module) {
    // Collect (stage, generic) pairs in post-order so inner pipelines come
    // before outer ones.  Rewriting happens after the walk completes to avoid
    // iterator invalidation from mutations made during traversal.
    SmallVector<std::pair<ktdf::StageOp, linalg::GenericOp>> work_items;
    WalkResult walk =
        module.walk<WalkOrder::PostOrder>([&](ktdf::StageOp stage) {
          SmallVector<linalg::GenericOp> generics;
          if (failed(collectReductionGenericOps(stage, compute_, generics)))
            return WalkResult::interrupt();
          for (auto generic : generics) work_items.emplace_back(stage, generic);
          return WalkResult::advance();
        });
    if (walk.wasInterrupted()) return failure();

    // Process inner pipelines first (guaranteed by post-order collection).
    // Each generic is valid at the time its rewrite runs because inner rewrites
    // only mutate their own pipeline's stages, not the enclosing ones.
    for (auto& [stage, generic] : work_items)
      if (failed(rewritePipeline(stage, generic))) return failure();

    return success();
  }

  // -------------------------------------------------------------------------
  // Rewrite the ktdf.pipeline that contains `compute_stage` for the given
  // `generic_op` (which has outer-dim reduction dims to expose).
  // -------------------------------------------------------------------------
  LogicalResult rewritePipeline(ktdf::StageOp compute_stage,
                                linalg::GenericOp generic_op) {
    // --- Collect per-dimension reduction sizes ---
    // Each reduction dimension gets its own scf.for loop.  The total shrink
    // factor R = product(dim_sizes[]) is used only for FIFO resizing.
    ReductionInfo reduction_info;
    FailureOr<bool> exposable =
        collectReductionInfo(generic_op, compute_, reduction_info);
    if (failed(exposable)) return failure();
    if (!*exposable) return success();

    // An FIFO-fed tensor held in outs() is replaced by the per-iteration
    // slice, so its result cannot be consumed.  Reject before mutating
    // anything.
    {
      unsigned fifo_in_operand = *findFifoInOperandIdx(generic_op);
      unsigned num_inputs = generic_op.getInputs().size();
      if (fifo_in_operand >= num_inputs &&
          !generic_op.getResult(fifo_in_operand - num_inputs).use_empty()) {
        return generic_op.emitError(
            PASS_NAME ": the result of the FIFO-fed operand is used");
      }
    }
    SmallVector<int64_t>& input_dims = reduction_info.input_dims;
    SmallVector<int64_t>& dim_sizes = reduction_info.dim_sizes;
    int64_t reduction_size = reduction_info.reduction_size;

    // --- Get the parent pipeline ---
    auto inner_pipeline = compute_stage->getParentOfType<ktdf::PipelineOp>();
    if (!inner_pipeline) {
      compute_stage.emitError(PASS_NAME
                              ": compute stage has no parent pipeline");
      return failure();
    }

    MLIRContext* ctx = inner_pipeline.getContext();
    IRRewriter rewriter(ctx);
    Location loc = inner_pipeline.getLoc();

    // -----------------------------------------------------------------------
    // 1. Find the load stage: the sibling whose depends_out token appears in
    //    the compute stage's depends_in.  Its single FIFO-dest data_transfer
    //    identifies fifo_in (a ktdf.private result) by result index.
    // -----------------------------------------------------------------------
    ktdf::PrivateOp priv_op = inner_pipeline.getPrivateOp();
    if (!priv_op) {
      inner_pipeline.emitError(PASS_NAME ": no ktdf.private in pipeline");
      return failure();
    }

    ktdf::StageOp load_stage =
        ktdf::StageFactory::findLoadStage(inner_pipeline, compute_stage);
    if (!load_stage) {
      inner_pipeline.emitError(
          PASS_NAME ": cannot find load stage upstream of compute stage");
      return failure();
    }

    // From the load stage, find the data_transfer whose FIFO destination feeds
    // the linalg.generic inputs in the compute stage.
    Value orig_fifo_in =
        findFifoInTransfer(inner_pipeline, load_stage, generic_op);
    if (!orig_fifo_in) return failure();

    // Validate that fifo_in is a ktdf.private result.
    auto orig_fifo_in_result = dyn_cast<OpResult>(orig_fifo_in);
    if (!orig_fifo_in_result || orig_fifo_in_result.getOwner() != priv_op) {
      inner_pipeline.emitError(PASS_NAME
                               ": fifo_in is not a ktdf.private result");
      return failure();
    }
    unsigned fifo_in_idx = orig_fifo_in_result.getResultNumber();

    // Build a map: only shrink the input FIFO (fifo_in_idx) — the one whose
    // destination feeds linalg.generic ins().  Accumulator and other FIFOs
    // must keep their original sizes; shrinking them by reduction_size would
    // corrupt the accumulator slot that carries the running result.
    llvm::DenseMap<unsigned, ktdf::FifoSlotType> shrunken_fifo_map;
    SmallVector<Type> new_result_types(priv_op.getResultTypes());
    {
      auto fifo_type = dyn_cast<ktdf::FifoSlotType>(
          priv_op.getResult(fifo_in_idx).getType());
      if (!fifo_type) {
        inner_pipeline.emitError(PASS_NAME ": fifo_in is not a FifoSlotType");
        return failure();
      }
      int64_t num_elems = fifo_type.getNumElements();
      if (num_elems % reduction_size != 0) {
        inner_pipeline.emitError(PASS_NAME
                                 ": input FIFO element count not divisible by "
                                 "reduction_size");
        return failure();
      }
      auto shrunken = ktdf::FifoSlotType::get(
          ctx, fifo_type.getSrc(), fifo_type.getDest(),
          num_elems / reduction_size, fifo_type.getElementType());
      shrunken_fifo_map[fifo_in_idx] = shrunken;
      new_result_types[fifo_in_idx] = shrunken;
    }

    // Replace priv_op with a new one carrying all shrunken FIFO types.
    rewriter.setInsertionPoint(priv_op);
    auto new_priv = ktdf::PrivateOp::create(rewriter, loc, new_result_types);
    rewriter.mergeBlocks(&priv_op.getRegion().front(),
                         &new_priv.getRegion().front(), {});

    // Patch every fifo.allocate inside the new private body.
    new_priv.getRegion().front().walk([&](ktdf::FifoAllocateOp alloc) {
      for (auto& [idx, shrunken] : shrunken_fifo_map) {
        auto orig_type =
            dyn_cast<ktdf::FifoSlotType>(priv_op.getResult(idx).getType());
        if (orig_type && alloc.getResult(0).getType() == orig_type)
          alloc.getResult(0).setType(shrunken);
      }
    });

    for (auto [old_res, new_res] :
         llvm::zip(priv_op.getResults(), new_priv.getResults()))
      old_res.replaceAllUsesWith(new_res);
    rewriter.eraseOp(priv_op);

    Value fifo_in = new_priv.getResult(fifo_in_idx);

    // fifo_in_partial: the other FIFO-dest transfer in the load stage — the
    // one that conditionally sends the previous chunk's partial result to the
    // compute stage for accumulator seeding.  It is any FIFO-dest transfer
    // whose destination is not fifo_in.
    Value fifo_in_partial;
    load_stage.getBody()->walk([&](ktdf::DataTransferOp dt) {
      if (dt.isDestFifo() && dt.getDestination() != fifo_in) {
        fifo_in_partial = dt.getDestination();
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });

    // is_first_chunk: the i1 condition that guards the scf.if in the load
    // stage (true on the first chunk, which skips the partial transfer).
    // It is the condition of the first scf.if in the load stage body.
    Value is_first_chunk;
    load_stage.getBody()->walk([&](scf::IfOp if_op) {
      is_first_chunk = if_op.getCondition();
      return WalkResult::interrupt();
    });

    if (fifo_in_partial && !is_first_chunk) {
      inner_pipeline.emitError(
          PASS_NAME
          ": found partial FIFO but no scf.if condition in load stage");
      return failure();
    }

    // fifo_out: the fifo_slot operand of the write_to_fifo whose tensor input
    // is directly produced by generic_op (i.e. generic_op.getResult(0) is the
    // first operand of the write_to_fifo).  When the generic feeds another op
    // first (e.g. a second-stage SIMD reduction after SplitReduction),
    // this will be null and we take the non-FIFO path in rewriteComputeStage.
    // One per result: a compute reducing a pair writes each half to a slot of
    // its own.  A result without a write_to_fifo (e.g. a top-k whose counter
    // or passthrough results are dead) stays null and is only loop-carried.
    SmallVector<Value> fifo_outs(generic_op.getNumResults());
    for (unsigned r = 0; r < generic_op.getNumResults(); ++r) {
      for (Operation* user : generic_op.getResult(r).getUsers()) {
        if (auto write_op = dyn_cast<ktdf::WriteToFifoOp>(user)) {
          fifo_outs[r] = write_op.getFifoSlot();
          break;
        }
      }
    }

    // Per-iteration input slice tensor: same shape as the generic's data
    // operand but size-1 in every operand dimension a reduction dimension
    // indexes.
    // Example: input [1, 256, 64] with reduction dims [1] → slice [1, 1, 64].
    // For non-contiguous reduction dims (e.g. [0, 2] of [d0, d1, d2]) both
    // axes independently become 1, e.g. [1, d1, 1].
    auto slice_tensor_type = cast<RankedTensorType>(
        getFifoInOperand(generic_op, *findFifoInOperandIdx(generic_op)).getType());
    SmallVector<int64_t> slice_shape(slice_tensor_type.getShape().begin(),
                                     slice_tensor_type.getShape().end());
    for (int64_t input_dim : input_dims)
      slice_shape[static_cast<size_t>(input_dim)] = 1;
    auto one_row_tensor_type =
        RankedTensorType::get(slice_shape, slice_tensor_type.getElementType());

    // -----------------------------------------------------------------------
    // 1b. Patch data_transfer static sizes for any transfer that uses a
    //     shrunken FIFO.
    // -----------------------------------------------------------------------
    patchDataTransferSizes(inner_pipeline, new_priv, shrunken_fifo_map, ctx);

    // -----------------------------------------------------------------------
    // 2. Build shared constants before the inner pipeline.
    // -----------------------------------------------------------------------
    rewriter.setInsertionPoint(inner_pipeline);
    Value start = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value step = arith::ConstantIndexOp::create(rewriter, loc, 1);

    // Per-dim "last index" constants (dim_size - 1).
    SmallVector<Value> last_vals;
    for (int64_t sz : dim_sizes)
      last_vals.push_back(
          arith::ConstantIndexOp::create(rewriter, loc, sz - 1));

    // -----------------------------------------------------------------------
    // 3. Find the "conditional store" stage.
    // -----------------------------------------------------------------------
    ktdf::StageOp conditional_store_stage =
        ktdf::StageFactory::findStoreStage(inner_pipeline, compute_stage);

    // -----------------------------------------------------------------------
    // 4. Rewrite every stage.
    // -----------------------------------------------------------------------
    for (auto stage : inner_pipeline.getStages()) {
      if (stage == compute_stage) {
        if (failed(rewriteComputeStage(
                rewriter, loc, ctx, stage, generic_op, one_row_tensor_type,
                fifo_in, fifo_outs, fifo_in_partial, is_first_chunk, dim_sizes,
                start, step, last_vals,
                reduction_info.output_only_reduction_dims,
                reduction_info.output_only_dim_sizes))) {
          return failure();
        }
      } else if (stage == conditional_store_stage) {
        rewriteConditionalStoreStage(rewriter, loc, ctx, stage, dim_sizes,
                                     start, step, last_vals);
      } else if (stage == load_stage) {
        if (failed(rewriteLoadStage(rewriter, loc, ctx, stage, dim_sizes, start,
                                    step, input_dims,
                                    slice_tensor_type.getRank(), fifo_in)))
          return failure();
      } else {
        rewritePlainStage(rewriter, loc, ctx, stage, dim_sizes, start, step);
      }
    }

    return success();
  }

  // -------------------------------------------------------------------------
  // Wrap the entire body of a plain (non-compute, non-conditional) stage in
  // N nested scf.for loops, one per reduction dimension.  All existing ops
  // move into the innermost loop body.
  // Returns the NestedForResult so callers have access to their IVs if needed.
  // -------------------------------------------------------------------------
  NestedForResult rewritePlainStage(IRRewriter& rewriter, Location loc,
                                    MLIRContext* ctx, ktdf::StageOp stage,
                                    ArrayRef<int64_t> dim_sizes, Value start,
                                    Value step) {
    Block* body = stage.getBody();

    // Capture an iterator to the first original op *before* the loop shell is
    // prepended.  iplist iterators survive insertions elsewhere in the list, so
    // this remains valid after buildNestedForLoops runs.
    auto first_original = body->begin();

    rewriter.setInsertionPointToStart(body);
    auto nested =
        buildNestedForLoops(rewriter, loc, ctx, dim_sizes, start, step);

    // Splice [first_original, body->end()) into the innermost loop body before
    // its yield.  body and inner_body are different lists so body->end() is a
    // safe past-the-end sentinel for the source range.
    Block* inner_body = nested.innermost_loop.getBody();
    Operation* inner_term = inner_body->getTerminator();
    inner_body->getOperations().splice(inner_term->getIterator(),
                                       body->getOperations(), first_original,
                                       body->end());

    return nested;
  }

  // -------------------------------------------------------------------------
  // Patch a single main-input data_transfer that is already inside the
  // innermost reduction loop: shrink its source sizes at every input
  // dimension a reduction dimension indexes to 1 and add the corresponding
  // loop IV to its source map.  `input_dims` holds those input dimensions,
  // one per loop in `nested`.
  //
  // Two cases for the map result at input dimension d:
  //   a) Zero constant (pre-chunking) — replace with the loop IV.
  //   b) Non-zero expression (post-chunking chunk-base) — add the loop IV.
  //
  // Fails if an input dimension has no counterpart in the source memref.
  // -------------------------------------------------------------------------
  LogicalResult patchInputTransfer(ktdf::DataTransferOp dt,
                                   const NestedForResult& nested,
                                   ArrayRef<int64_t> input_dims,
                                   int64_t tensor_rank, MLIRContext* ctx) {
    auto sizes_attr = dt.getStaticSourceSizes();
    if (!sizes_attr) return success();
    int64_t memref_rank = static_cast<int64_t>(sizes_attr->size());
    // Stage coarsening may have introduced extra leading dimensions into the
    // source memref (to express additional granularity), so the input
    // dimensions sit at an offset from the right relative to the linalg
    // tensor rank.
    int64_t rank_offset = memref_rank - tensor_rank;

    // The memref dimension of each input dimension.  One that falls outside
    // the memref would leave its loop reading the whole range every
    // iteration, so it is an error rather than a dimension to skip.
    SmallVector<unsigned> memref_dims;
    for (int64_t input_dim : input_dims) {
      int64_t dim = input_dim + rank_offset;
      if (dim < 0 || dim >= memref_rank)
        return dt.emitError(PASS_NAME)
               << ": input dim " << input_dim
               << " has no counterpart in the rank-" << memref_rank
               << " source of the transfer";
      memref_dims.push_back(static_cast<unsigned>(dim));
    }

    // --- 1. Set size to 1 at each memref reduction dimension ---
    SmallVector<int64_t> new_sizes(sizes_attr->begin(), sizes_attr->end());
    for (unsigned dim : memref_dims) new_sizes[dim] = 1;
    dt.setStaticSourceSizesAttr(DenseI64ArrayAttr::get(ctx, new_sizes));

    // --- 2. Rewrite source_map + source_indices ---
    // The source indices are AffineMap operands, not a flat per-dimension
    // list — constant indices live inside the map as affine constants.
    //
    // Two cases for the map result at the reduction dimension d:
    //
    //   a) It is a zero constant — the pre-chunking shape (index = 0).
    //      Append a new dim for the reduction IV and replace the result.
    //      Combined index: nested.ivs[i]
    //
    //   b) It is any non-zero expression — ReductionDimChunking has already
    //      encoded a chunk-base offset here (e.g. d_j * chunk_size where
    //      d_j is the chunk loop IV).  We must keep that base and add the
    //      new reduction IV on top:
    //        new_result[d] = existing + new_dim_expr
    //      so the combined index is: chunk_base + nested.ivs[i].
    //
    // Note: after ReductionDimChunking the expression is AffineBinaryOpExpr
    // (d_j * chunk_size), not a bare AffineDimExpr, so we cannot use
    // dyn_cast<AffineDimExpr> as the discriminant — use isZero() instead.
    std::optional<AffineMap> maybe_map = dt.getSourceMap();
    if (!maybe_map) return success();
    AffineMap map = *maybe_map;

    unsigned base_iv_dim = map.getNumDims();
    SmallVector<AffineExpr> new_results(map.getResults().begin(),
                                        map.getResults().end());
    SmallVector<Value> new_indices(dt.getSourceIndices().begin(),
                                   dt.getSourceIndices().end());
    unsigned extra_dims = 0;
    for (auto [i, dim] : llvm::enumerate(memref_dims)) {
      AffineExpr existing = new_results[dim];
      unsigned new_dim = base_iv_dim + extra_dims++;
      AffineExpr new_iv_expr = getAffineDimExpr(new_dim, ctx);
      auto const_expr = dyn_cast<AffineConstantExpr>(existing);
      if (const_expr && const_expr.getValue() == 0) {
        // Case (a): no prior chunking — replace outright with the IV.
        new_results[dim] = new_iv_expr;
      } else {
        // Case (b): chunk-base already encoded — add the reduction IV.
        new_results[dim] = existing + new_iv_expr;
      }
      new_indices.push_back(nested.ivs[i]);
    }

    AffineMap new_map = AffineMap::get(base_iv_dim + extra_dims,
                                       map.getNumSymbols(), new_results, ctx);
    dt.setSourceMapAttr(AffineMapAttr::get(new_map));
    dt.getSourceIndicesMutable().assign(new_indices);
    return success();
  }

  // -------------------------------------------------------------------------
  // Rewrite the load stage:
  //   - The partial accumulator transfer (scf.if that conditionally sends the
  //     previous chunk's result) stays outside the reduction loop — it is a
  //     once-per-chunk operation.
  //   - The main input transfer (dest == fifo_in) is moved inside the new
  //     reduction scf.for loop, with its source size and address patched.
  //
  // Example (input_dim=1 in a 1x256x64 tensor, source memref 2x1x256x64):
  //   before: data_transfer from %src[%b, 0, 0, 0] size [1, 1, 256, 64]
  //                          to fifo_in size [16384]
  //           scf.if %is_first {} else {
  //             data_transfer from %partial[...] to fifo_in_partial size [64]
  //           }
  //   after:  scf.if %is_first {} else {
  //             data_transfer from %partial[...] to fifo_in_partial size [64]
  //           }
  //           scf.for %r = 0 to 256 {
  //             data_transfer from %src[%b, 0, %r, 0] size [1, 1, 1, 64]
  //                            to fifo_in size [64]
  //           }
  // -------------------------------------------------------------------------
  LogicalResult rewriteLoadStage(IRRewriter& rewriter, Location loc,
                                 MLIRContext* ctx, ktdf::StageOp stage,
                                 ArrayRef<int64_t> dim_sizes, Value start,
                                 Value step, ArrayRef<int64_t> input_dims,
                                 int64_t tensor_rank, Value fifo_in) {
    Block* body = stage.getBody();

    // Find the main input transfer (dest == fifo_in).
    ktdf::DataTransferOp main_transfer;
    body->walk([&](ktdf::DataTransferOp dt) {
      if (dt.isDestFifo() && dt.getDestination() == fifo_in) {
        main_transfer = dt;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });

    // fifo_in is the destination of a transfer in this stage (that is how
    // findFifoInTransfer chose it), so only that transfer is ever patched.
    assert(main_transfer &&
           "no data_transfer in the load stage writes fifo_in");

    // Build the reduction loop shell at the end of the stage body (after all
    // existing ops), so the scf.if for the partial stays before the loop.
    rewriter.setInsertionPointToEnd(body);
    auto nested =
        buildNestedForLoops(rewriter, loc, ctx, dim_sizes, start, step);

    // Move the main input transfer into the innermost loop body (before yield).
    Block* inner_body = nested.innermost_loop.getBody();
    Operation* inner_term = inner_body->getTerminator();
    main_transfer->moveBefore(inner_term);

    // Patch sizes and address map of the main transfer now that it is inside
    // the reduction loop.
    return patchInputTransfer(main_transfer, nested, input_dims, tensor_rank,
                              ctx);
  }

  // -------------------------------------------------------------------------
  // Rewrite the compute stage with N nested scf.for loops (one per
  // reduction dim), each carrying the accumulator tensor as iter_arg.
  //
  // The accumulator is seeded with tensor.empty before the outermost loop, or
  // with the generic's init when that states the value it starts from (see
  // isReductionInitSeed).  Cross-chunk partial accumulation is the
  // responsibility of the combine scf.if already present in the stage body.
  //
  //   %seed = tensor.empty()   (or the generic's init)
  //   scf.for %r0 = 0 to D0 iter_args(%a0 = %seed) {loop_type = reduction}
  //     ...
  //       %slice = ktdf.read_from_fifo fifo_in
  //       %updated = linalg.generic(%slice, %aInner)
  //       if (all ivs == last): ktdf.write_to_fifo %updated, fifo_out
  //       scf.yield %updated
  //     ...
  //   scf.yield %r0_result
  // -------------------------------------------------------------------------
  LogicalResult rewriteComputeStage(
      IRRewriter& rewriter, Location loc, MLIRContext* ctx,
      ktdf::StageOp stage, linalg::GenericOp generic_op,
      RankedTensorType one_row_tensor_type, Value fifo_in,
      ArrayRef<Value> fifo_outs, Value fifo_in_partial, Value is_first_chunk,
      ArrayRef<int64_t> dim_sizes, Value start, Value step,
      ArrayRef<Value> last_vals,
      ArrayRef<int64_t> output_only_reduction_dims = {},
      ArrayRef<int64_t> output_only_dim_sizes = {}) {
    Block* body = stage.getBody();

    // Collect existing ops to erase after the rewrite.
    SmallVector<Operation*> to_erase;
    for (auto& op : *body) to_erase.push_back(&op);

    // Build where the compute stands, so what its body reads from around it --
    // a register materialize-registers hoisted in front of it, say -- is
    // already in front of the loops, and what reads its result is behind them.
    rewriter.setInsertionPoint(generic_op);

    const unsigned results = static_cast<unsigned>(generic_op.getNumResults());

    // When the FIFO-fed operand is an outs() operand (empty ins()), the result
    // at the same position is that tensor itself.  It is replaced by the
    // per-iteration slice rather than carried, so it is not loop-carried.
    const unsigned num_inputs = generic_op.getInputs().size();
    const unsigned fifo_in_operand = *findFifoInOperandIdx(generic_op);
    const bool fifo_in_is_out = fifo_in_operand >= num_inputs;
    // Result number of the FIFO-fed tensor, or `results` (none) otherwise.
    const unsigned fifo_in_result =
        fifo_in_is_out ? fifo_in_operand - num_inputs : results;

    // Result r -> index into the loop-carried values (-1 if not carried).
    SmallVector<int> carry_idx(results, -1);
    SmallVector<unsigned> carried;
    for (unsigned r = 0; r < results; ++r) {
      if (r == fifo_in_result) continue;
      carry_idx[r] = static_cast<int>(carried.size());
      carried.push_back(r);
    }

    // Accumulator seeds: tensor.empty, shaped like the generic's own output for
    // that result, unless the generic's init states the value the accumulator
    // starts from (isReductionInitSeed), which then seeds the loops itself. It
    // already stands in front of the generic, and being used, it outlives the
    // erasure below.
    SmallVector<Value> seeds;
    for (unsigned r : carried) {
      Value init = generic_op.getOutputs()[r];
      if (isReductionInitSeed(init)) {
        seeds.push_back(init);
        continue;
      }
      auto out_type = cast<RankedTensorType>(init.getType());
      seeds.push_back(tensor::EmptyOp::create(rewriter, loc, out_type.getShape(),
                                              out_type.getElementType())
                          .getResult());
    }

    // Build the nested FIFO-driven loops, threading each accumulator through
    // every level.
    auto nested =
        buildNestedForLoops(rewriter, loc, ctx, dim_sizes, start, step, seeds);

    // Now populate the innermost FIFO-driven loop body (before its yield).
    scf::ForOp innermost = nested.innermost_loop;
    Operation* inner_yield = innermost.getBody()->getTerminator();

    OpBuilder body_builder(inner_yield);

    // The iter_args of the innermost loop are the accumulators carried in.
    ValueRange carries = innermost.getRegionIterArgs();

    // read_from_fifo: one slice per innermost iteration.
    auto slice = ktdf::ReadFromFifoOp::create(body_builder, loc,
                                              one_row_tensor_type, fifo_in);

    // -----------------------------------------------------------------------
    // Output-only reduction dims (e.g. k-slots in top-k): build an inner
    // scf.for nest around the linalg.generic clone.  Each loop iterates one
    // such dimension, carries the corresponding accumulator tensors as
    // iter_args, slices the k-spanning outputs to one slot per iteration, runs
    // the generic with linalg.index N replaced by the loop IV, and inserts the
    // result back into the full tensor.
    //
    // For dims NOT present in the k-spanning set (indexing map has no d_k),
    // the full tensor is passed directly and updated in place each iteration —
    // the last write (at k = K-1) wins, which is correct because those dims are
    // updated identically for all k slots.
    // -----------------------------------------------------------------------
    const bool has_output_only_loops = !output_only_reduction_dims.empty();

    // After the k-loop nest is built (or direct clone if no output-only dims),
    // `final_results[r]` holds the Value that represents result r after all
    // k-iterations.
    SmallVector<Value> final_results(results);

    if (!has_output_only_loops) {
      // No output-only loops: clone the generic directly in the expert loop,
      // exactly as before.
      IRMapping mapping;
      mapping.map(getFifoInOperand(generic_op, fifo_in_operand),
                  slice.getResult());
      for (unsigned r : carried)
        mapping.map(generic_op.getOutputs()[r], carries[carry_idx[r]]);
      auto new_generic = cast<linalg::GenericOp>(
          body_builder.clone(*generic_op.getOperation(), mapping));
      if (fifo_in_is_out)
        new_generic.getResult(fifo_in_result).setType(one_row_tensor_type);
      for (unsigned r : carried)
        final_results[r] = new_generic.getResult(r);
    } else {
      // Output-only dims present: tile the generic with tile_size = 1 for
      // output-only reduction dims using mlir::linalg::tileLinalgOp.
      IRMapping mapping;
      mapping.map(getFifoInOperand(generic_op, fifo_in_operand),
                  slice.getResult());
      for (unsigned r : carried)
        mapping.map(generic_op.getOutputs()[r], carries[carry_idx[r]]);
      auto cloned_generic = cast<linalg::GenericOp>(
          body_builder.clone(*generic_op.getOperation(), mapping));
      if (fifo_in_is_out)
        cloned_generic.getResult(fifo_in_result).setType(one_row_tensor_type);

      SmallVector<int64_t> tile_sizes(cloned_generic.getNumLoops(), 0);
      for (int64_t dim : output_only_reduction_dims)
        tile_sizes[dim] = 1;

      linalg::LinalgTilingOptions tiling_options;
      tiling_options.setTileSizes(tile_sizes);
      tiling_options.setLoopType(linalg::LinalgTilingLoopType::Loops);

      IRRewriter tile_rewriter(body_builder);
      auto maybe_tiling =
          linalg::tileLinalgOp(tile_rewriter, cloned_generic, tiling_options);
      if (failed(maybe_tiling)) {
        return cloned_generic->emitError(
            PASS_NAME ": failed to tile output-only reduction loops");
      }

      // Annotate created loops with reduction and output-only loop attributes.
      for (Operation* loop_op : maybe_tiling->loops) {
        loop_op->setAttr("loop_type",
                         ktdf::LoopTypeAttr::get(ctx, ktdf::LoopType::ReductionLoop));
        loop_op->setAttr("ktdf.output_only_loop", UnitAttr::get(ctx));
      }

      // Tile size is 1 on output-only dims, so linalg.index(d) within the tiled
      // generic is always 0. Replace it with a constant 0 and fold the
      // tiling-generated `affine.apply (d0 + d1)(index, iv)` down to iv.
      // Only dims tiled with size 1 qualify: for a tile size T > 1 the index
      // ranges over [0, T) and must be kept.
      {
        OpBuilder::InsertionGuard guard(tile_rewriter);
        linalg::LinalgOp tiled = maybe_tiling->op;
        SmallVector<linalg::IndexOp> index_ops;
        tiled->walk([&](linalg::IndexOp idx_op) {
          int64_t dim = static_cast<int64_t>(idx_op.getDim());
          if (llvm::is_contained(output_only_reduction_dims, dim) &&
              tile_sizes[dim] == 1)
            index_ops.push_back(idx_op);
        });
        if (!index_ops.empty()) {
          tile_rewriter.setInsertionPointToStart(tiled.getBlock());
          Value zero =
              arith::ConstantIndexOp::create(tile_rewriter, tiled.getLoc(), 0);
          for (linalg::IndexOp idx_op : index_ops) {
            SmallVector<Operation*> users(idx_op->getUsers());
            tile_rewriter.replaceOp(idx_op, zero);
            for (Operation* user : users) {
              auto apply_op = dyn_cast<affine::AffineApplyOp>(user);
              if (!apply_op) continue;
              tile_rewriter.setInsertionPoint(apply_op);
              OpFoldResult folded = affine::makeComposedFoldedAffineApply(
                  tile_rewriter, apply_op.getLoc(), apply_op.getAffineMap(),
                  getAsOpFoldResult(apply_op.getMapOperands()));
              tile_rewriter.replaceOp(
                  apply_op, getValueOrCreateConstantIndexOp(
                                tile_rewriter, apply_op.getLoc(), folded));
            }
          }
          if (zero.use_empty()) tile_rewriter.eraseOp(zero.getDefiningOp());
        }
      }

      // Restore the FIFO operand of the tiled generic to slice.getResult()
      // directly. tileLinalgOp treated outs operands as loop-carried destinations
      // and generated extract_slice from loop iter_args, but the FIFO slice is
      // constant across all k-iterations and fed directly by read_from_fifo.
      if (fifo_in_is_out) {
        Value old_init =
            maybe_tiling->op.getDpsInitOperand(fifo_in_result)->get();
        maybe_tiling->op.getDpsInitOperand(fifo_in_result)
            ->set(slice.getResult());
        if (auto ext = old_init.getDefiningOp<tensor::ExtractSliceOp>()) {
          if (ext->use_empty()) ext->erase();
        }
        for (Operation* user : llvm::make_early_inc_range(
                 maybe_tiling->op->getResult(fifo_in_result).getUsers())) {
          if (auto ins = dyn_cast<tensor::InsertSliceOp>(user)) {
            ins.getResult().replaceAllUsesWith(ins.getDest());
            ins.erase();
          }
        }
      } else {
        Value old_in =
            maybe_tiling->op.getDpsInputOperand(fifo_in_operand)->get();
        maybe_tiling->op.getDpsInputOperand(fifo_in_operand)
            ->set(slice.getResult());
        if (auto ext = old_in.getDefiningOp<tensor::ExtractSliceOp>()) {
          if (ext->use_empty()) ext->erase();
        }
      }

      // Erase the intermediate cloned generic that was tiled.
      cloned_generic->erase();

      for (unsigned r : carried)
        final_results[r] = maybe_tiling->tensorResults[r];
    }  // end has_output_only_loops

    // Replace the placeholder yield in the expert (FIFO-driven) innermost loop
    // with the actual accumulated values.
    for (unsigned r : carried)
      inner_yield->setOperand(carry_idx[r], final_results[r]);

    rewriter.setInsertionPointAfter(nested.outermost_loop);

    const bool writes_fifo =
        llvm::any_of(fifo_outs, [](Value slot) { return slot != Value{}; });
    if (writes_fifo) {
      // Emit the guarded writes on the last expert iteration inside the
      // innermost expert loop.  Results without a FIFO slot are loop-carried.
      OpBuilder after_builder(inner_yield);
      Value is_last = buildAllLast(after_builder, loc, nested.ivs, last_vals);
      auto last_if = scf::IfOp::create(after_builder, loc, TypeRange{}, is_last,
                                       /*withElseRegion=*/false);
      OpBuilder then_builder(last_if.getThenRegion().front().getTerminator());
      for (unsigned r : carried) {
        if (!fifo_outs[r]) continue;
        ktdf::WriteToFifoOp::create(then_builder, loc, final_results[r],
                                    fifo_outs[r]);
      }
    } else {
      // The generic's result feeds other ops (e.g. a downstream SIMD
      // reduction). Replace all uses of the original generic with the
      // final results.
      for (unsigned r : carried) {
        generic_op.getResult(r).replaceAllUsesWith(
            nested.outermost_loop.getResult(carry_idx[r]));
      }
      // write_to_fifo has no results so use_empty() is always true; exclude
      // it from the erase list so it is preserved together with the ops that
      // feed it (G2 etc).
      llvm::erase_if(
          to_erase, [](Operation* op) { return isa<ktdf::WriteToFifoOp>(op); });
    }

    // Erase original body ops (reverse order, only if unused).
    for (auto* op : llvm::reverse(to_erase))
      if (op->use_empty()) rewriter.eraseOp(op);

    return success();
  }
  // -------------------------------------------------------------------------
  // Rewrite the conditional-store stage with N nested scf.for loops:
  //   scf.for %r0 = 0 to D0
  //     scf.for %r1 = 0 to D1
  //       ...
  //         <all original body ops except the data_transfers>
  //         if (all ivs == last):
  //           <the data_transfers>
  // -------------------------------------------------------------------------
  void rewriteConditionalStoreStage(IRRewriter& rewriter, Location loc,
                                    MLIRContext* ctx, ktdf::StageOp stage,
                                    ArrayRef<int64_t> dim_sizes, Value start,
                                    Value step, ArrayRef<Value> last_vals) {
    Block* body = stage.getBody();

    // Find the data_transfers that must be conditioned.  A compute stores one
    // result per accumulator, and each store is a transfer of its own.
    SmallVector<ktdf::DataTransferOp> transfers;
    for (Operation& op : *body)
      if (auto xfer = dyn_cast<ktdf::DataTransferOp>(&op))
        transfers.push_back(xfer);

    // Capture an iterator to the first original op *before* the loop shell is
    // prepended.  iplist iterators survive insertions elsewhere in the list, so
    // this remains valid after buildNestedForLoops runs.
    auto first_original = body->begin();

    rewriter.setInsertionPointToStart(body);
    auto nested =
        buildNestedForLoops(rewriter, loc, ctx, dim_sizes, start, step);
    Block* inner_body = nested.innermost_loop.getBody();
    Operation* inner_term = inner_body->getTerminator();

    // Splice [first_original, body->end()) into the innermost loop body before
    // its yield.
    inner_body->getOperations().splice(inner_term->getIterator(),
                                       body->getOperations(), first_original,
                                       body->end());

    if (transfers.empty()) return;  // no transfer found — nothing to guard

    // Wrap the data_transfers in one scf.if (all ivs == last).  Every one of
    // them carries a partial until the last iteration, so guarding a subset
    // would store a partial result.
    //
    // The if goes at the last of them: a transfer's address may be computed
    // between two transfers, and that has to stay in front of the if to still
    // dominate the transfer that reads it.
    rewriter.setInsertionPoint(transfers.back());
    Value is_last = buildAllLast(rewriter, loc, nested.ivs, last_vals);
    auto if_op = scf::IfOp::create(rewriter, loc, TypeRange{}, is_last,
                                   /*withElseRegion=*/false);
    // Move the transfers inside the then-block, keeping their order.
    Operation* then_term = if_op.getThenRegion().front().getTerminator();
    for (auto xfer : transfers) xfer->moveBefore(then_term);
  }
};

}  // namespace

auto mlir::ktdf::createReductionLoopExposurePass() -> std::unique_ptr<Pass> {
  return std::make_unique<ReductionLoopExposurePass>();
}
