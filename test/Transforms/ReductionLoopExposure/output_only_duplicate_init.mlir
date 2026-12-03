// RUN: dataflow-scheduler-opt --reduction-loop-exposure %s | FileCheck %s

// Regression test: two accumulators of the same type whose outs() operands are
// the SAME SSA value (e.g. two identical zero-splat constants uniqued by the
// greedy driver / canonicalizer).  ReductionLoopExposure must still thread each
// accumulator through its OWN loop-carried iter_arg, i.e. wire the carried outs
// by operand position and not through a Value-keyed IRMapping (which would
// collapse both onto the last iter_arg).
//
//   outs[0] (data):  (d0,d1,d2,d3) -> (d0,d1,d2)  -- FIFO-fed, no d3
//   outs[1] (acc0):  (d0,d2)  \  both are %cst_zero, the same SSA value
//   outs[2] (acc1):  (d0,d2)  /
//   outs[3] (acc2):  (d0,d3,d2)                    -- spanning over d3
//
// Expected: the FIFO-driven d1 loop has THREE iter_args (acc0, acc1, acc2),
// and the generic's carried outs in the output-only d3 loop come from three
// distinct d1 iter_args -- acc0 and acc1 must not both read the same one.

// CHECK-LABEL: module @local_schedule_0
// CHECK:         func.func @local_schedule_0

// The FIFO-driven loop (d1) carries three distinct accumulators.
// CHECK:                 scf.for %[[D1:[^ ]*]] = {{.*}} iter_args(%[[A0:[^ ]*]] = {{.*}}, %[[A1:[^ ]*]] = {{.*}}, %[[A2:[^ ]*]] = {{.*}})
// CHECK:                   = ktdf.read_from_fifo

// The d3 loop carries them forward one-to-one: its inits are A0, A1, A2 in
// order (not A0/A0 or A1/A1).
// CHECK:                   scf.for %[[D3:[^ ]*]] = {{.*}} iter_args({{.*}} = {{.*}}, {{.*}} = %[[A0]], {{.*}} = %[[A1]], {{.*}} = %[[A2]])

// CHECK:                     linalg.generic
// CHECK:                   } {ktdf.output_only_loop, loop_type = #ktdf.loop_type<reduction_loop>}

// The d1 loop yields three distinct results, and each one is a distinct d3 result.
// CHECK:                   scf.yield %[[R1:[^,]*]], %[[R2:[^,]*]], %[[R3:[^ ]*]] :
// CHECK:                 } {loop_type = #ktdf.loop_type<reduction_loop>}

// ---------------------------------------------------------------------------
// Input IR (as produced by SplitReductionInnerOuterDimPass)
// ---------------------------------------------------------------------------
#map_data = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#map_acc0 = affine_map<(d0, d1, d2, d3) -> (d0, d2)>
#map_acc1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>

#set_in  = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 + 63 >= 0)>
#set_out = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 + 63 >= 0)>

module {
  module {
    func.func @output_only_reduction(%arg0: index, %arg1: index)
        attributes {grid = [1]} {
      call @local_schedule_0(%arg0, %arg1) : (index, index) -> ()
      return
    }
    func.func private @local_schedule_0(index, index)
  }
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  module @local_schedule_0 {
    func.func @local_schedule_0(%arg0: index, %arg1: index)
        attributes {grid = [1]} {
      %c0  = arith.constant 0 : index
      %c1  = arith.constant 1 : index
      %c2  = arith.constant 2 : index

      // Initial accumulator tensors.
      // %cst_zero seeds BOTH acc0 and acc1 (same SSA value, same type).
      // acc2 [1x2x64xf16] – spans d3 (size 2), running max per slot.
      %cst_zero    = arith.constant dense<0.0>    : tensor<1x64xf16>
      %cst_neg_inf = arith.constant dense<0xFC00> : tensor<1x2x64xf16>

      %in_view = ktdp.construct_memory_view %arg0, sizes: [2, 4, 64], strides: [256, 64, 1] {
        coordinate_set = #set_in,
        memory_space   = #ktdp.memory_space<global>
      } : memref<2x4x64xf16>

      %out_view = ktdp.construct_memory_view %arg1, sizes: [2, 2, 64], strides: [128, 64, 1] {
        coordinate_set = #set_out,
        memory_space   = #ktdp.memory_space<global>
      } : memref<2x2x64xf16>

      %in_cast  = memref.memory_space_cast %in_view  : memref<2x4x64xf16>  to memref<2x4x64xf16,  "DDR">
      %out_cast = memref.memory_space_cast %out_view : memref<2x2x64xf16>  to memref<2x2x64xf16,  "DDR">

      ktdf.pipeline {
        %priv:4 = ktdf.private ->
            (memref<2x1x4x64xf16, "L1">, memref<2x1x2x64xf16, "L1">,
             !ktdf.token, !ktdf.token) {
          %a  = memref.alloc() : memref<2x1x4x64xf16, "L1">
          %b  = memref.alloc() : memref<2x1x2x64xf16, "L1">
          %t0 = ktdf.create_token : !ktdf.token
          %t1 = ktdf.create_token : !ktdf.token
          ktdf.private_yield %a, %b, %t0, %t1
              : memref<2x1x4x64xf16, "L1">, memref<2x1x2x64xf16, "L1">,
                !ktdf.token, !ktdf.token
        }

        // Load stage: move one input tile (1x4x64) into local memory.
        ktdf.stage depends_in(none) depends_out(%priv#2) {
          scf.for %i = %c0 to %c2 step %c1 {
            %s = arith.subi %i, %c0 : index
            %d = arith.divsi %s, %c1 : index
            ktdf.data_transfer from %in_cast[%i, 0, 0] size [1, 4, 64]
                                to %priv#0[%d, 0, 0, 0] size [1, 1, 4, 64]
                : memref<2x4x64xf16, "DDR">, memref<2x1x4x64xf16, "L1">
          } {loop_type = #ktdf.loop_type<parallel_loop>}
        } {applicable_units = ["L1LU"]}

        // Compute stage: FIFO-driven (d1) + output-only (d3) reduction.
        ktdf.stage depends_in(%priv#2) depends_out(%priv#3) {
          scf.for %i = %c0 to %c2 step %c1 {
            ktdf.pipeline {
              // FIFO in:  256xf16 = 1×4×64 (full d1 slice per outer iteration).
              // FIFO out: 128xf16 = 1×2×64 (the acc1 result spanning d3).
              %slots:4 = ktdf.private ->
                  (!ktdf.fifo.slot<"L1LU" -> "SFU", 256xf16>,
                   !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>,
                   !ktdf.token, !ktdf.token) {
                %f0 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 256xf16>
                %f1 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>
                %t2 = ktdf.create_token : !ktdf.token
                %t3 = ktdf.create_token : !ktdf.token
                ktdf.private_yield %f0, %f1, %t2, %t3
                    : !ktdf.fifo.slot<"L1LU" -> "SFU", 256xf16>,
                      !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>,
                      !ktdf.token, !ktdf.token
              }

              // Load sub-stage: stream the full 1x4x64 tile into the FIFO.
              ktdf.stage depends_in(none) depends_out(%slots#2) {
                %s  = arith.subi %i, %c0 : index
                %d  = arith.divsi %s, %c1 : index
                ktdf.data_transfer from %priv#0[%d, 0, 0, 0] size [1, 1, 4, 64]
                                   to %slots#0 size [256]
                    : memref<2x1x4x64xf16, "L1">,
                      !ktdf.fifo.slot<"L1LU" -> "SFU", 256xf16>
              } {applicable_units = ["L1LU"]}

              // Compute sub-stage: all-outs generic.
              //   outs[0] data  (d0,d1,d2) – FIFO-fed tensor<1x4x64xf16>
              //   outs[1] acc0  (d0,d2)    – running sum,   %cst_zero
              //   outs[2] acc1  (d0,d2)    – running count, %cst_zero (same value)
              //   outs[3] acc2  (d0,d3,d2) – running max, tensor<1x2x64xf16>
              ktdf.stage depends_in(%slots#2) depends_out(%slots#3) {
                %data_tile = ktdf.read_from_fifo %slots#0
                    : <"L1LU" -> "SFU", 256xf16> -> tensor<1x4x64xf16>

                %results:4 = linalg.generic {
                  indexing_maps = [#map_data, #map_acc0, #map_acc0, #map_acc1],
                  iterator_types = ["parallel", "reduction", "parallel", "reduction"]
                } outs(%data_tile, %cst_zero, %cst_zero, %cst_neg_inf
                         : tensor<1x4x64xf16>, tensor<1x64xf16>, tensor<1x64xf16>, tensor<1x2x64xf16>) {
                ^bb0(%v_data: f16, %v_acc0: f16, %v_cnt: f16, %v_acc2: f16):
                  %one    = arith.constant 1.0 : f16
                  %gt     = arith.cmpf ogt, %v_data, %v_acc2 : f16
                  %new_a2 = arith.select %gt, %v_data, %v_acc2 : f16
                  %new_a0 = arith.addf %v_acc0, %v_data : f16
                  %new_c  = arith.addf %v_cnt, %one : f16
                  linalg.yield %v_data, %new_a0, %new_c, %new_a2 : f16, f16, f16, f16
                } -> (tensor<1x4x64xf16>, tensor<1x64xf16>, tensor<1x64xf16>, tensor<1x2x64xf16>)

                // Only acc2 (spanning d3) is written to the output FIFO.
                ktdf.write_to_fifo %results#3, %slots#1
                    : tensor<1x2x64xf16>, <"SFU" -> "L1SU", 128xf16>
              } {applicable_units = ["SFU"]}

              // Store sub-stage: drain the output FIFO to local memory.
              ktdf.stage depends_in(%slots#3) depends_out(none) {
                %s = arith.subi %i, %c0 : index
                %d = arith.divsi %s, %c1 : index
                ktdf.data_transfer from %slots#1 size [128]
                                   to %priv#1[%d, 0, 0, 0] size [1, 1, 2, 64]
                    : !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>,
                      memref<2x1x2x64xf16, "L1">
              } {applicable_units = ["L1SU"]}
            }
          } {loop_type = #ktdf.loop_type<parallel_loop>}
        } {applicable_units = ["L1LU", "SFU", "L1SU"]}

        // Store stage: write results to global memory.
        ktdf.stage depends_in(%priv#3) depends_out(none) {
          scf.for %i = %c0 to %c2 step %c1 {
            %s = arith.subi %i, %c0 : index
            %d = arith.divsi %s, %c1 : index
            ktdf.data_transfer from %priv#1[%d, 0, 0, 0] size [1, 1, 2, 64]
                                to %out_cast[%i, 0, 0] size [1, 2, 64]
                : memref<2x1x2x64xf16, "L1">, memref<2x2x64xf16, "DDR">
          } {loop_type = #ktdf.loop_type<parallel_loop>}
        } {applicable_units = ["L1SU"]}
      }
      return
    }
  }
}
