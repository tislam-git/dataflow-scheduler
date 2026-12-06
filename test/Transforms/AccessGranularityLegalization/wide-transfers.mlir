// RUN: dataflow-scheduler-opt --access-granularity-legalization %s | FileCheck %s

// Verify the access granularity of transfers wider than any single hardware
// access.  fitAccess() finds no access that covers such a request, so the
// granule is the largest access that evenly tiles the innermost dimension
// (fitLargestAccess()), and the transfer is not widened.
//
// MNILU / MNISU: word_size = 64 bytes, access_granularity = [1] word.
//   One access = 64 bytes = 32 x f16.
// L1LU: word_size = 1 byte, access_granularity = [64, 8, 2] words.
// L1SU: word_size = 1 byte, access_granularity = [64, 2] words.

ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<"DDR" = "DDR", "L1" = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// ---------------------------------------------------------------------------
// MNILU load of [1, 64, 64] f16 = 8192 bytes = 128 words: no single access
// covers it.  Innermost 64 x f16 = 128 bytes = 2 words, tiled by the 1-word
// access, so the granule is 32 x f16 rather than the whole 4096.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @wide_load_single_word_access
// CHECK: ktdf.data_transfer from %{{.*}}[0, 0, 0] size [1, 64, 64] to %{{.*}}[0, 0, 0] size [1, 64, 64]
// CHECK-SAME:   {dataflow_scheduler.access_granularity = 32 : i64}
// CHECK-SAME:   : memref<4x64x64xf16, "DDR">, memref<1x64x64xf16, "L1">

module {
  func.func @wide_load_single_word_access(%src: memref<4x64x64xf16, "DDR">) {
    ktdf.pipeline {
      %p:2 = ktdf.private -> (memref<1x64x64xf16, "L1">, !ktdf.token) {
        %buf = memref.alloc() : memref<1x64x64xf16, "L1">
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %buf, %t : memref<1x64x64xf16, "L1">, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%p#1) {
        ktdf.data_transfer from %src[0, 0, 0] size [1, 64, 64] to %p#0[0, 0, 0] size [1, 64, 64]
            : memref<4x64x64xf16, "DDR">, memref<1x64x64xf16, "L1">
      } {applicable_units = ["MNILU"]}
    }
    return
  }
}

// ---------------------------------------------------------------------------
// L1LU load of [4, 64] f16 = 512 bytes: wider than the 64-byte access.
// Innermost 128 bytes is tiled by the 64-byte access, so the granule is
// 32 x f16.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @wide_load_multi_size_access
// CHECK: ktdf.data_transfer from %{{.*}}[0, 0] size [4, 64] to %{{.*}}[0, 0] size [4, 64]
// CHECK-SAME:   {dataflow_scheduler.access_granularity = 32 : i64}
// CHECK-SAME:   : memref<4x64xf16, "L1">, memref<4x64xf16, "L1">

module {
  func.func @wide_load_multi_size_access(%src: memref<4x64xf16, "L1">) {
    ktdf.pipeline {
      %p:2 = ktdf.private -> (memref<4x64xf16, "L1">, !ktdf.token) {
        %buf = memref.alloc() : memref<4x64xf16, "L1">
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %buf, %t : memref<4x64xf16, "L1">, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%p#1) {
        ktdf.data_transfer from %src[0, 0] size [4, 64] to %p#0[0, 0] size [4, 64]
            : memref<4x64xf16, "L1">, memref<4x64xf16, "L1">
      } {applicable_units = ["L1LU"]}
    }
    return
  }
}

// ---------------------------------------------------------------------------
// L1LU load of [8, 12] f16 = 192 bytes: wider than the 64-byte access.
// Innermost 24 bytes is not a multiple of 64, so the largest access that
// tiles it is 8 bytes = 4 x f16.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @wide_load_smaller_tiling_access
// CHECK: ktdf.data_transfer from %{{.*}}[0, 0] size [8, 12] to %{{.*}}[0, 0] size [8, 12]
// CHECK-SAME:   {dataflow_scheduler.access_granularity = 4 : i64}
// CHECK-SAME:   : memref<8x12xf16, "L1">, memref<8x12xf16, "L1">

module {
  func.func @wide_load_smaller_tiling_access(%src: memref<8x12xf16, "L1">) {
    ktdf.pipeline {
      %p:2 = ktdf.private -> (memref<8x12xf16, "L1">, !ktdf.token) {
        %buf = memref.alloc() : memref<8x12xf16, "L1">
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %buf, %t : memref<8x12xf16, "L1">, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%p#1) {
        ktdf.data_transfer from %src[0, 0] size [8, 12] to %p#0[0, 0] size [8, 12]
            : memref<8x12xf16, "L1">, memref<8x12xf16, "L1">
      } {applicable_units = ["L1LU"]}
    }
    return
  }
}

// ---------------------------------------------------------------------------
// MNISU store of [1, 4, 64] f16 = 512 bytes = 8 words: no single access
// covers it.  Innermost 128 bytes = 2 words, so the granule is 32 x f16.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @wide_store_single_word_access
// CHECK: ktdf.data_transfer from %{{.*}}[0, 0, 0] size [1, 4, 64] to %{{.*}}[0, 0, 0] size [1, 4, 64]
// CHECK-SAME:   {dataflow_scheduler.access_granularity = 32 : i64}
// CHECK-SAME:   : memref<1x4x64xf16, "L1">, memref<4x4x64xf16, "DDR">

module {
  func.func @wide_store_single_word_access(%dst: memref<4x4x64xf16, "DDR">) {
    ktdf.pipeline {
      %p:2 = ktdf.private -> (memref<1x4x64xf16, "L1">, !ktdf.token) {
        %buf = memref.alloc() : memref<1x4x64xf16, "L1">
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %buf, %t : memref<1x4x64xf16, "L1">, !ktdf.token
      }
      ktdf.stage depends_in(%p#1) depends_out(none) {
        ktdf.data_transfer from %p#0[0, 0, 0] size [1, 4, 64] to %dst[0, 0, 0] size [1, 4, 64]
            : memref<1x4x64xf16, "L1">, memref<4x4x64xf16, "DDR">
      } {applicable_units = ["MNISU"]}
    }
    return
  }
}

// ---------------------------------------------------------------------------
// L1SU store of [2, 64] f16 from a FIFO = 256 bytes: wider than the 64-byte
// access.  Innermost 128 bytes is tiled by the 64-byte access, so the granule
// is 32 x f16.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @wide_store_from_fifo
// CHECK: ktdf.data_transfer from %{{.*}} size [128] to %{{.*}}[0, 0] size [2, 64]
// CHECK-SAME:   {dataflow_scheduler.access_granularity = 32 : i64}
// CHECK-SAME:   : !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, memref<2x64xf16, "L1">

module {
  func.func @wide_store_from_fifo(%dst: memref<2x64xf16, "L1">) {
    ktdf.pipeline {
      %p:2 = ktdf.private -> (!ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, !ktdf.token) {
        %slot = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %slot, %t : !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, !ktdf.token
      }
      ktdf.stage depends_in(%p#1) depends_out(none) {
        ktdf.data_transfer from %p#0 size [128] to %dst[0, 0] size [2, 64]
            : !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, memref<2x64xf16, "L1">
      } {applicable_units = ["L1SU"]}
    }
    return
  }
}

// ---------------------------------------------------------------------------
// MNILU load of [2, 48] f16: innermost 96 bytes is not a whole number of
// 64-byte words, so no access tiles it.  The whole transfer is kept as the
// granule (unchanged behaviour).
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @wide_load_no_tiling_access
// CHECK: ktdf.data_transfer from %{{.*}}[0, 0] size [2, 48] to %{{.*}}[0, 0] size [2, 48]
// CHECK-SAME:   {dataflow_scheduler.access_granularity = 96 : i64}
// CHECK-SAME:   : memref<2x48xf16, "DDR">, memref<2x48xf16, "L1">

module {
  func.func @wide_load_no_tiling_access(%src: memref<2x48xf16, "DDR">) {
    ktdf.pipeline {
      %p:2 = ktdf.private -> (memref<2x48xf16, "L1">, !ktdf.token) {
        %buf = memref.alloc() : memref<2x48xf16, "L1">
        %t = ktdf.create_token : !ktdf.token
        ktdf.private_yield %buf, %t : memref<2x48xf16, "L1">, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%p#1) {
        ktdf.data_transfer from %src[0, 0] size [2, 48] to %p#0[0, 0] size [2, 48]
            : memref<2x48xf16, "DDR">, memref<2x48xf16, "L1">
      } {applicable_units = ["MNILU"]}
    }
    return
  }
}
