// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" %s | FileCheck %s

// An scf.if in the body of a buffer-semantics linalg.generic, with a condition
// computed outside the generic (the test of a loop index, as in the topk
// K-loop). Its result is yielded as an output and used nowhere else.
//
// It is lowered to a result-less scf.if that stores the new value to the
// output's buffer inside the branch that sets it:
//   - the vectors the branch reads from buffers are loaded again inside it,
//     rather than used from above the scf.if;
//   - the branch that yields the accumulator unchanged stores nothing, and an
//     else left with nothing in it is dropped;
//   - the final write-back of the generic skips the output the scf.if stored.
// The body ops outside the scf.if still read the accumulator as it was loaded
// before it.

#map_in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map_out = affine_map<(d0, d1, d2) -> (d0, d2)>

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  // CHECK-LABEL: func.func @if_sets_counter
  func.func @if_sets_counter() attributes {grid = [2]} {
    %l1lu0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %l1lu1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %sfu0  = dataflow.get_unit {core = 0 : i32, name = "C0-SFU",  type = "SFU"}  : index
    %sfu1  = dataflow.get_unit {core = 1 : i32, name = "C1-SFU",  type = "SFU"}  : index
    %tile_id = ktdp.get_compute_tile_id : index
    %c0  = arith.constant 0 : index
    %c1  = arith.constant 1 : index
    %c4  = arith.constant 4 : index
    %map_l1lu = uniform.def_immutable_mapping([%c0 -> %l1lu0], [%c1 -> %l1lu1]) : index
    %u_l1lu   = uniform.query_map(map:%map_l1lu, key:%tile_id) : index
    %map_sfu  = uniform.def_immutable_mapping([%c0 -> %sfu0],  [%c1 -> %sfu1])  : index
    %u_sfu    = uniform.query_map(map:%map_sfu,  key:%tile_id) : index

    %alloc_l1 = memref.alloc() : memref<1x4x64xf16, "L1">
    %fifo = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>

    ktdf_lowering.execute_on %u_l1lu {
      scf.for %i = %c0 to %c4 step %c1 {
        ktdf.data_transfer from %alloc_l1[%c0, %i, %c0] size [1, 1, 64] to %fifo size [64]
            : memref<1x4x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
      }
    }
    ktdf_lowering.execute_on %u_sfu {
      %counter = memref.alloc() : memref<1x64xf16, "SFU_REG">
      %idx_sel = memref.alloc() : memref<1x64xf16, "SFU_REG">
      %zero = arith.constant 0.0 : f16
      linalg.fill ins(%zero : f16) outs(%counter : memref<1x64xf16, "SFU_REG">)
      linalg.fill ins(%zero : f16) outs(%idx_sel : memref<1x64xf16, "SFU_REG">)
      scf.for %i = %c0 to %c4 step %c1 {
        %input = ktdf.read_from_fifo %fifo : !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16> -> memref<1x1x64xf16>
        %is_first = arith.cmpi eq, %i, %c0 : index
        // CHECK:     dataflow.receive
        // The accumulators are read before the scf.if, for the ops outside it.
        // CHECK:       %[[CNT:[0-9]+]] = agen.vector_load %[[CNT_BUF:[0-9a-z_]+]][
        // CHECK:       %[[SEL:[0-9]+]] = agen.vector_load %[[SEL_BUF:[0-9a-z_]+]][
        // The idx_sel select reads the counter as it was before the branch.
        // CHECK:       vectorchain.element_wise_selection %{{[0-9]+}} ? %[[CNT]] : %[[SEL]]
        // The branch loads the counter again and stores the result back.
        // CHECK:       scf.if %{{[0-9]+}} {
        // CHECK-NEXT:    %[[CNT_IN:[0-9]+]] = agen.vector_load %[[CNT_BUF]][
        // CHECK:         vectorchain.binary %[[CNT_IN]], %{{[0-9]+}} {binary_op = #vectorchain<binary_operator add>
        // CHECK:         agen.vector_store %{{[0-9]+}}, %[[CNT_BUF]][
        // CHECK-NEXT:  }{{$}}
        // Only the output the scf.if did not set is written back afterwards.
        // CHECK-NEXT:  agen.vector_store %{{[0-9]+}}, %[[SEL_BUF]][
        // CHECK-NOT:   scf.if
        linalg.generic {
          indexing_maps = [#map_in, #map_out, #map_out],
          iterator_types = ["parallel", "reduction", "parallel"]
        } ins(%input : memref<1x1x64xf16>)
          outs(%counter, %idx_sel : memref<1x64xf16, "SFU_REG">, memref<1x64xf16, "SFU_REG">) {
        ^bb0(%in: f16, %cnt: f16, %sel: f16):
          %picked = arith.select %is_first, %cnt, %sel : f16
          %cnt_next = scf.if %is_first -> (f16) {
            %one = arith.constant 1.0 : f16
            %n = arith.addf %cnt, %one : f16
            scf.yield %n : f16
          } else {
            scf.yield %cnt : f16
          }
          linalg.yield %cnt_next, %picked : f16, f16
        }
      } {loop_type = #ktdf.loop_type<reduction_loop>}
    }
    return
  }
}
