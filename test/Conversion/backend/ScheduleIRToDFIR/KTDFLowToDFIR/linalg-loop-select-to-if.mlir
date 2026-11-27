// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" %s | FileCheck %s

// An arith.select in the body of a buffer-semantics linalg.generic whose
// condition is computed from a loop's induction variable, and whose result is
// stored to a register. The hardware cannot compare a loop variable, so the
// select cannot be lowered to an element-wise selection on a condition made
// from it. It is lowered as an scf.if that stores the value each side picks:
//   scf.if %cond { store %a, %reg } else { store %b, %reg }
// The scf.if is where the store was, as the register holds other values before
// it. A select on a condition made from data is still an element-wise
// selection.

#map_in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map_out = affine_map<(d0, d1, d2) -> (d0, d2)>

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  // CHECK-LABEL: func.func @loop_select_to_if
  func.func @loop_select_to_if() attributes {grid = [2]} {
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
      %scratch = memref.alloc() : memref<64xf16, "SFU_REG">
      %zero = arith.constant 0.0 : f16
      linalg.fill ins(%zero : f16) outs(%counter : memref<1x64xf16, "SFU_REG">)
      linalg.fill ins(%zero : f16) outs(%idx_sel : memref<1x64xf16, "SFU_REG">)
      scf.for %i = %c0 to %c4 step %c1 {
        %input = ktdf.read_from_fifo %fifo : !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16> -> memref<1x1x64xf16>
        %is_first = arith.cmpi eq, %i, %c0 : index
        // CHECK:       dataflow.receive
        // CHECK:       %[[FIRST:[0-9]+]] = arith.cmpi eq
        // CHECK:       agen.vector_load %[[CNT_BUF:[0-9a-z_]+]][
        // CHECK:       %[[SEL:[0-9]+]] = agen.vector_load %[[SEL_BUF:[0-9a-z_]+]][
        // The store that comes before the select writes the register as it was.
        // CHECK:       agen.vector_store %[[SEL]], %[[SCRATCH:[0-9a-z_]+]][
        // The select on the loop variable is a branch where its store was; each
        // side reads what it picks again and stores it to the register.
        // CHECK-NOT:   element_wise_selection %{{[0-9]+}} ? %{{[0-9]+}} : %[[SEL]]
        // CHECK:       scf.if %[[FIRST]] {
        // CHECK-NEXT:    %[[THEN:[0-9]+]] = agen.vector_load %[[CNT_BUF]][
        // CHECK-NEXT:    agen.vector_store %[[THEN]], %[[SCRATCH]][
        // CHECK-NEXT:  } else {
        // CHECK-NEXT:    %[[ELSE:[0-9]+]] = agen.vector_load %[[SEL_BUF]][
        // CHECK-NEXT:    agen.vector_store %[[ELSE]], %[[SCRATCH]][
        // CHECK-NEXT:  }{{$}}
        // The select on data is still an element-wise selection.
        // CHECK:       vectorchain.element_wise_compare
        // CHECK-NEXT:  vectorchain.element_wise_selection
        linalg.generic {
          indexing_maps = [#map_in, #map_out, #map_out],
          iterator_types = ["parallel", "reduction", "parallel"]
        } ins(%input : memref<1x1x64xf16>)
          outs(%counter, %idx_sel : memref<1x64xf16, "SFU_REG">, memref<1x64xf16, "SFU_REG">) {
        ^bb0(%in: f16, %cnt: f16, %sel: f16):
          memref.store %sel, %scratch[%c0] : memref<64xf16, "SFU_REG">
          %picked = arith.select %is_first, %cnt, %sel : f16
          memref.store %picked, %scratch[%c0] : memref<64xf16, "SFU_REG">
          %lt = arith.cmpf olt, %in, %cnt : f16
          %by_data = arith.select %lt, %in, %cnt : f16
          linalg.yield %by_data, %sel : f16, f16
        }
      } {loop_type = #ktdf.loop_type<reduction_loop>}
    }
    return
  }
}
