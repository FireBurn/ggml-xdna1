module {
  aie.device(npu1_1col) {
    %logical_core = aie.logical_tile<CoreTile>(0, 2)
    %logical_shim_noc = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_shim_noc_0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_mem = aie.logical_tile<MemTile>(?, ?)
    %logical_shim_noc_1 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @in_a0(%logical_shim_noc, {%logical_core}, 2 : i32) : !aie.objectfifo<memref<4096xi8>>  
    aie.objectfifo @in_b0(%logical_shim_noc_0, {%logical_mem}, 2 : i32) : !aie.objectfifo<memref<262144xi8>>  
    aie.objectfifo @in_b0_l1(%logical_mem, {%logical_core}, 2 : i32) {repeat_count = 6 : i32} : !aie.objectfifo<memref<4096xi8>>  
    aie.objectfifo.link [@in_b0] -> [@in_b0_l1]([] [0])
    aie.objectfifo @out_c0(%logical_core, {%logical_shim_noc_1}, 2 : i32) : !aie.objectfifo<memref<4096xi32>>  
    func.func private @"2d51a4dc_matmul_i8_i32"(memref<4096xi8>, memref<4096xi8>, memref<4096xi32>) attributes {link_with = "matmul_i8_i32_2d51a4dc.o"}
    func.func private @zero_i32(memref<4096xi32>) attributes {link_with = "matmul_i8_i32_2d51a4dc.o"}
    %core_0_2 = aie.core(%logical_core) {
      %c0 = arith.constant 0 : index
      %c9223372036854775807 = arith.constant 9223372036854775807 : index
      %c1 = arith.constant 1 : index
      scf.for %arg0 = %c0 to %c9223372036854775807 step %c1 {
        %c0_2 = arith.constant 0 : index
        %c6 = arith.constant 6 : index
        %c1_3 = arith.constant 1 : index
        scf.for %arg1 = %c0_2 to %c6 step %c1_3 {
          %0 = aie.objectfifo.acquire @out_c0(Produce, 1) : !aie.objectfifosubview<memref<4096xi32>>
          %1 = aie.objectfifo.subview.access %0[0] : !aie.objectfifosubview<memref<4096xi32>> -> memref<4096xi32>
          func.call @zero_i32(%1) : (memref<4096xi32>) -> ()
          %c0_4 = arith.constant 0 : index
          %c64 = arith.constant 64 : index
          %c1_5 = arith.constant 1 : index
          scf.for %arg2 = %c0_4 to %c64 step %c1_5 {
            %2 = aie.objectfifo.acquire @in_a0(Consume, 1) : !aie.objectfifosubview<memref<4096xi8>>
            %3 = aie.objectfifo.subview.access %2[0] : !aie.objectfifosubview<memref<4096xi8>> -> memref<4096xi8>
            %4 = aie.objectfifo.acquire @in_b0_l1(Consume, 1) : !aie.objectfifosubview<memref<4096xi8>>
            %5 = aie.objectfifo.subview.access %4[0] : !aie.objectfifosubview<memref<4096xi8>> -> memref<4096xi8>
            func.call @"2d51a4dc_matmul_i8_i32"(%3, %5, %1) : (memref<4096xi8>, memref<4096xi8>, memref<4096xi32>) -> ()
            aie.objectfifo.release @in_a0(Consume, 1)
            aie.objectfifo.release @in_b0_l1(Consume, 1)
          }
          aie.objectfifo.release @out_c0(Produce, 1)
        }
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<1572864xi8>, %arg1: memref<262144xi8>, %arg2: memref<24576xi32>) {
      %0 = aiex.dma_configure_task_for @in_a0 {
        aie.dma_bd(%arg0 : memref<1572864xi8>, 0, 1572864, [<size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1572864, stride = 1>]) {burst_length = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%0)
      %1 = aiex.dma_configure_task_for @in_b0 {
        aie.dma_bd(%arg1 : memref<262144xi8>, 0, 262144, [<size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>, <size = 262144, stride = 1>]) {burst_length = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%1)
      %2 = aiex.dma_configure_task_for @out_c0 {
        aie.dma_bd(%arg2 : memref<24576xi32>, 0, 24576, [<size = 1, stride = 0>, <size = 1, stride = 0>, <size = 1, stride = 0>, <size = 24576, stride = 1>]) {burst_length = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%2)
      aiex.dma_await_task(%2)
      aiex.dma_free_task(%0)
      aiex.dma_free_task(%1)
    }
  }
}
