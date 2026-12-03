// RUN: dataflow-scheduler-opt --reduction-dim-chunking %s | FileCheck %s

// A reduction whose linalg.generic has no ins(): the data tensor streamed from
// the FIFO is an outs() operand, updated in place next to the accumulator
// (e.g. a top-k).  The pass finds that operand through findFifoInOperandIdx
// instead of assuming the first input.
//
// The data is 1x256x64xf16 = 32 KiB, well within the default 1 MiB threshold,
// so one chunk covers it and the reduction is left as it is.

// CHECK-LABEL: func.func @no_inputs
// CHECK-NOT:     scf.for {{.*}} to %{{.*}} step {{.*}} {
// CHECK:         linalg.generic

#data = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#acc  = affine_map<(d0, d1, d2) -> (d0, d2)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @no_inputs(%src: memref<2x1x256x64xf16, "L1">, %dst: memref<2x1x64xf16, "L1">) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %init = arith.constant dense<0.0> : tensor<1x64xf16>
    ktdf.pipeline {
      %p:4 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 16384xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, !ktdf.token, !ktdf.token) {
        %i = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 16384xf16>
        %o = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>
        %t0 = ktdf.create_token : !ktdf.token
        %t1 = ktdf.create_token : !ktdf.token
        ktdf.private_yield %i, %o, %t0, %t1 : !ktdf.fifo.slot<"L1LU" -> "SFU", 16384xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, !ktdf.token, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%p#2) {
        ktdf.data_transfer from %src[%c0, 0, 0, 0] size [1, 1, 256, 64] to %p#0 size [16384] : memref<2x1x256x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 16384xf16>
      } {applicable_units = ["L1LU"]}
      ktdf.stage depends_in(%p#2) depends_out(%p#3) {
        %x = ktdf.read_from_fifo %p#0 : <"L1LU" -> "SFU", 16384xf16> -> tensor<1x256x64xf16>
        %r:2 = linalg.generic {indexing_maps = [#data, #acc], iterator_types = ["parallel", "reduction", "parallel"]} outs(%x, %init : tensor<1x256x64xf16>, tensor<1x64xf16>) {
        ^bb0(%v: f16, %acc: f16):
          %s = arith.addf %v, %acc : f16
          linalg.yield %v, %s : f16, f16
        } -> (tensor<1x256x64xf16>, tensor<1x64xf16>)
        ktdf.write_to_fifo %r#1, %p#1 : tensor<1x64xf16>, <"SFU" -> "L1SU", 64xf16>
      } {applicable_units = ["SFU"]}
      ktdf.stage depends_in(%p#3) depends_out(none) {
        ktdf.data_transfer from %p#1 size [64] to %dst[%c0, 0, 0] size [1, 1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<2x1x64xf16, "L1">
      } {applicable_units = ["L1SU"]}
    }
    return
  }
}
