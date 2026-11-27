// RUN: not dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" %s 2>&1 | FileCheck %s

// An scf.if in the body of a linalg.generic is lowered only in the shape
// linalg-scf-if-in-body.mlir shows: its condition is computed outside the
// generic, each result is yielded as an output and used nowhere else, and it
// does not read an output another scf.if has already stored to. Anything else
// would leave a vector behind for the body to read, and there is no register
// set aside for that, so it is an error naming the reason, raised before any of
// the generic has been rewritten.

#map_in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map_out = affine_map<(d0, d1, d2) -> (d0, d2)>

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  func.func @multi_use() attributes {grid = [2]} {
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
        linalg.generic {
          indexing_maps = [#map_in, #map_out, #map_out],
          iterator_types = ["parallel", "reduction", "parallel"]
        } ins(%input : memref<1x1x64xf16>)
          outs(%counter, %idx_sel : memref<1x64xf16, "SFU_REG">, memref<1x64xf16, "SFU_REG">) {
        ^bb0(%in: f16, %cnt: f16, %sel: f16):
          // CHECK: error: an scf.if result in a linalg.generic body is lowered only when it is yielded as an output and used nowhere else
          %n = scf.if %is_first -> (f16) {
            scf.yield %in : f16
          } else {
            scf.yield %cnt : f16
          }
          %m = arith.addf %n, %sel : f16
          linalg.yield %n, %m : f16, f16
        }
      } {loop_type = #ktdf.loop_type<reduction_loop>}
    }
    return
  }

  func.func @condition_in_body() attributes {grid = [2]} {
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
        linalg.generic {
          indexing_maps = [#map_in, #map_out, #map_out],
          iterator_types = ["parallel", "reduction", "parallel"]
        } ins(%input : memref<1x1x64xf16>)
          outs(%counter, %idx_sel : memref<1x64xf16, "SFU_REG">, memref<1x64xf16, "SFU_REG">) {
        ^bb0(%in: f16, %cnt: f16, %sel: f16):
          %c = arith.cmpf olt, %in, %cnt : f16
          // CHECK: error: scf.if in a linalg.generic body is lowered only when its condition is computed outside the generic
          %n = scf.if %c -> (f16) {
            scf.yield %in : f16
          } else {
            scf.yield %cnt : f16
          }
          linalg.yield %n, %sel : f16, f16
        }
      } {loop_type = #ktdf.loop_type<reduction_loop>}
    }
    return
  }

  func.func @reads_updated_output() attributes {grid = [2]} {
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
        linalg.generic {
          indexing_maps = [#map_in, #map_out, #map_out],
          iterator_types = ["parallel", "reduction", "parallel"]
        } ins(%input : memref<1x1x64xf16>)
          outs(%counter, %idx_sel : memref<1x64xf16, "SFU_REG">, memref<1x64xf16, "SFU_REG">) {
        ^bb0(%in: f16, %cnt: f16, %sel: f16):
          %a = scf.if %is_first -> (f16) {
            %t = arith.addf %cnt, %cnt : f16
            scf.yield %t : f16
          } else {
            scf.yield %cnt : f16
          }
          // CHECK: error: an scf.if in a linalg.generic body reads an output that an earlier scf.if sets
          %b = scf.if %is_first -> (f16) {
            %t = arith.addf %cnt, %cnt : f16
            scf.yield %t : f16
          } else {
            scf.yield %cnt : f16
          }
          linalg.yield %a, %b : f16, f16
        }
      } {loop_type = #ktdf.loop_type<reduction_loop>}
    }
    return
  }
}
