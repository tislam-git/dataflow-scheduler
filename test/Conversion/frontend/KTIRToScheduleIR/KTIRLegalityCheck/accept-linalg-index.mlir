// RUN: dataflow-scheduler-opt --ktir-legality-check %s | FileCheck %s
#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL: func.func @index_guard
func.func @index_guard(%a: tensor<4x8xf16>, %o: tensor<4xf16>) -> tensor<4xf16> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 1.000000e+00 : f16
  %r = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "reduction"]}
       ins(%a : tensor<4x8xf16>) outs(%o : tensor<4xf16>) {
  ^bb0(%in: f16, %out: f16):
    // CHECK: linalg.index 1
    %i = linalg.index 1 : index
    %first = arith.cmpi eq, %i, %c0 : index
    %v = scf.if %first -> (f16) {
      scf.yield %cst : f16
    } else {
      %s = arith.addf %out, %in : f16
      scf.yield %s : f16
    }
    linalg.yield %v : f16
  } -> tensor<4xf16>
  return %r : tensor<4xf16>
}
