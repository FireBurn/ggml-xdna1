; ModuleID = '/home/fireburn/ggml-xdna1/kernels-mt/gemm_128x1536x64/main_core_0_2.peano-compat.ll'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p:20:32-i1:8:32-i8:8:32-i16:16:32-i32:32:32-f32:32:32-i64:32-f64:32-a:0:32-n32"
target triple = "aie2"

@_anonymous0 = external local_unnamed_addr global [3 x i32]
@in_a0_cons_buff_1 = external global [4096 x i8]
@in_a0_cons_buff_0 = external global [4096 x i8]
@in_b0_l1_cons_buff_1 = external global [4096 x i8]
@in_b0_l1_cons_buff_0 = external global [4096 x i8]
@out_c0_buff_1 = external global [4096 x i32]
@out_c0_buff_0 = external global [4096 x i32]

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn
declare void @llvm.aie2.acquire(i32, i32) #0

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn
declare void @llvm.aie2.release(i32, i32) #0

declare void @"2d51a4dc_matmul_i8_i32"(ptr, ptr, ptr) local_unnamed_addr

declare void @zero_i32(ptr) local_unnamed_addr

define void @core_0_2() local_unnamed_addr {
  store i32 0, ptr @_anonymous0, align 4
  store i32 0, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  store i32 0, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  br label %.preheader

.preheader:                                       ; preds = %0, %124
  %1 = phi i64 [ 0, %0 ], [ %130, %124 ]
  tail call void @llvm.aie2.acquire(i32 52, i32 -1)
  %2 = load i32, ptr @_anonymous0, align 4
  %cond = icmp eq i32 %2, 1
  %spec.select = select i1 %cond, ptr @out_c0_buff_1, ptr @out_c0_buff_0
  tail call void @zero_i32(ptr nonnull %spec.select)
  br label %3

3:                                                ; preds = %3, %.preheader
  %4 = phi i64 [ 0, %.preheader ], [ %58, %3 ]
  tail call void @llvm.aie2.acquire(i32 49, i32 -1)
  %5 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %cond1 = icmp eq i32 %5, 1
  %spec.select4 = select i1 %cond1, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %6 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2 = icmp eq i32 %6, 1
  %7 = select i1 %cond2, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4, ptr nonnull %7, ptr nonnull %spec.select)
  tail call void @llvm.aie2.release(i32 48, i32 1)
  %8 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %9 = add i32 %8, 1
  %10 = icmp sgt i32 %9, 1
  %11 = add i32 %8, -1
  %12 = select i1 %10, i32 %11, i32 %9
  store i32 %12, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  tail call void @llvm.aie2.release(i32 50, i32 1)
  %13 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %14 = add i32 %13, 1
  %15 = icmp sgt i32 %14, 1
  %16 = add i32 %13, -1
  %17 = select i1 %15, i32 %16, i32 %14
  store i32 %17, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  tail call void @llvm.aie2.acquire(i32 49, i32 -1)
  %18 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %cond1.15 = icmp eq i32 %18, 1
  %spec.select4.16 = select i1 %cond1.15, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %19 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2.17 = icmp eq i32 %19, 1
  %20 = select i1 %cond2.17, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4.16, ptr nonnull %20, ptr nonnull %spec.select)
  tail call void @llvm.aie2.release(i32 48, i32 1)
  %21 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %22 = add i32 %21, 1
  %23 = icmp sgt i32 %22, 1
  %24 = add i32 %21, -1
  %25 = select i1 %23, i32 %24, i32 %22
  store i32 %25, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  tail call void @llvm.aie2.release(i32 50, i32 1)
  %26 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %27 = add i32 %26, 1
  %28 = icmp sgt i32 %27, 1
  %29 = add i32 %26, -1
  %30 = select i1 %28, i32 %29, i32 %27
  store i32 %30, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  tail call void @llvm.aie2.acquire(i32 49, i32 -1)
  %31 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %cond1.2 = icmp eq i32 %31, 1
  %spec.select4.2 = select i1 %cond1.2, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %32 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2.2 = icmp eq i32 %32, 1
  %33 = select i1 %cond2.2, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4.2, ptr nonnull %33, ptr nonnull %spec.select)
  tail call void @llvm.aie2.release(i32 48, i32 1)
  %34 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %35 = add i32 %34, 1
  %36 = icmp sgt i32 %35, 1
  %37 = add i32 %34, -1
  %38 = select i1 %36, i32 %37, i32 %35
  store i32 %38, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  tail call void @llvm.aie2.release(i32 50, i32 1)
  %39 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %40 = add i32 %39, 1
  %41 = icmp sgt i32 %40, 1
  %42 = add i32 %39, -1
  %43 = select i1 %41, i32 %42, i32 %40
  store i32 %43, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %44 = or disjoint i64 %4, 3
  tail call void @llvm.aie2.acquire(i32 49, i32 -1)
  %45 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %cond1.3 = icmp eq i32 %45, 1
  %spec.select4.3 = select i1 %cond1.3, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %46 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2.3 = icmp eq i32 %46, 1
  %47 = select i1 %cond2.3, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4.3, ptr nonnull %47, ptr nonnull %spec.select)
  tail call void @llvm.aie2.release(i32 48, i32 1)
  %48 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %49 = add i32 %48, 1
  %50 = icmp sgt i32 %49, 1
  %51 = add i32 %48, -1
  %52 = select i1 %50, i32 %51, i32 %49
  store i32 %52, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  tail call void @llvm.aie2.release(i32 50, i32 1)
  %53 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %54 = add i32 %53, 1
  %55 = icmp sgt i32 %54, 1
  %56 = add i32 %53, -1
  %57 = select i1 %55, i32 %56, i32 %54
  store i32 %57, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %58 = add nuw nsw i64 %4, 4
  %59 = icmp samesign ult i64 %44, 23
  br i1 %59, label %3, label %60

60:                                               ; preds = %3
  tail call void @llvm.aie2.release(i32 53, i32 1)
  %61 = load i32, ptr @_anonymous0, align 4
  %62 = add i32 %61, 1
  %63 = icmp sgt i32 %62, 1
  %64 = add i32 %61, -1
  %65 = select i1 %63, i32 %64, i32 %62
  store i32 %65, ptr @_anonymous0, align 4
  tail call void @llvm.aie2.acquire(i32 52, i32 -1)
  %66 = load i32, ptr @_anonymous0, align 4
  %cond.1 = icmp eq i32 %66, 1
  %spec.select.1 = select i1 %cond.1, ptr @out_c0_buff_1, ptr @out_c0_buff_0
  tail call void @zero_i32(ptr nonnull %spec.select.1)
  br label %67

67:                                               ; preds = %67, %60
  %68 = phi i64 [ 0, %60 ], [ %122, %67 ]
  tail call void @llvm.aie2.acquire(i32 49, i32 -1)
  %69 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %cond1.1 = icmp eq i32 %69, 1
  %spec.select4.1 = select i1 %cond1.1, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %70 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2.1 = icmp eq i32 %70, 1
  %71 = select i1 %cond2.1, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4.1, ptr nonnull %71, ptr nonnull %spec.select.1)
  tail call void @llvm.aie2.release(i32 48, i32 1)
  %72 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %73 = add i32 %72, 1
  %74 = icmp sgt i32 %73, 1
  %75 = add i32 %72, -1
  %76 = select i1 %74, i32 %75, i32 %73
  store i32 %76, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  tail call void @llvm.aie2.release(i32 50, i32 1)
  %77 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %78 = add i32 %77, 1
  %79 = icmp sgt i32 %78, 1
  %80 = add i32 %77, -1
  %81 = select i1 %79, i32 %80, i32 %78
  store i32 %81, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  tail call void @llvm.aie2.acquire(i32 49, i32 -1)
  %82 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %cond1.1.1 = icmp eq i32 %82, 1
  %spec.select4.1.1 = select i1 %cond1.1.1, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %83 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2.1.1 = icmp eq i32 %83, 1
  %84 = select i1 %cond2.1.1, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4.1.1, ptr nonnull %84, ptr nonnull %spec.select.1)
  tail call void @llvm.aie2.release(i32 48, i32 1)
  %85 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %86 = add i32 %85, 1
  %87 = icmp sgt i32 %86, 1
  %88 = add i32 %85, -1
  %89 = select i1 %87, i32 %88, i32 %86
  store i32 %89, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  tail call void @llvm.aie2.release(i32 50, i32 1)
  %90 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %91 = add i32 %90, 1
  %92 = icmp sgt i32 %91, 1
  %93 = add i32 %90, -1
  %94 = select i1 %92, i32 %93, i32 %91
  store i32 %94, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  tail call void @llvm.aie2.acquire(i32 49, i32 -1)
  %95 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %cond1.1.2 = icmp eq i32 %95, 1
  %spec.select4.1.2 = select i1 %cond1.1.2, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %96 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2.1.2 = icmp eq i32 %96, 1
  %97 = select i1 %cond2.1.2, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4.1.2, ptr nonnull %97, ptr nonnull %spec.select.1)
  tail call void @llvm.aie2.release(i32 48, i32 1)
  %98 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %99 = add i32 %98, 1
  %100 = icmp sgt i32 %99, 1
  %101 = add i32 %98, -1
  %102 = select i1 %100, i32 %101, i32 %99
  store i32 %102, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  tail call void @llvm.aie2.release(i32 50, i32 1)
  %103 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %104 = add i32 %103, 1
  %105 = icmp sgt i32 %104, 1
  %106 = add i32 %103, -1
  %107 = select i1 %105, i32 %106, i32 %104
  store i32 %107, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %108 = or disjoint i64 %68, 3
  tail call void @llvm.aie2.acquire(i32 49, i32 -1)
  %109 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %cond1.1.3 = icmp eq i32 %109, 1
  %spec.select4.1.3 = select i1 %cond1.1.3, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %110 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2.1.3 = icmp eq i32 %110, 1
  %111 = select i1 %cond2.1.3, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4.1.3, ptr nonnull %111, ptr nonnull %spec.select.1)
  tail call void @llvm.aie2.release(i32 48, i32 1)
  %112 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %113 = add i32 %112, 1
  %114 = icmp sgt i32 %113, 1
  %115 = add i32 %112, -1
  %116 = select i1 %114, i32 %115, i32 %113
  store i32 %116, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  tail call void @llvm.aie2.release(i32 50, i32 1)
  %117 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %118 = add i32 %117, 1
  %119 = icmp sgt i32 %118, 1
  %120 = add i32 %117, -1
  %121 = select i1 %119, i32 %120, i32 %118
  store i32 %121, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %122 = add nuw nsw i64 %68, 4
  %123 = icmp samesign ult i64 %108, 23
  br i1 %123, label %67, label %124

124:                                              ; preds = %67
  tail call void @llvm.aie2.release(i32 53, i32 1)
  %125 = load i32, ptr @_anonymous0, align 4
  %126 = add i32 %125, 1
  %127 = icmp sgt i32 %126, 1
  %128 = add i32 %125, -1
  %129 = select i1 %127, i32 %128, i32 %126
  store i32 %129, ptr @_anonymous0, align 4
  %130 = add nuw nsw i64 %1, 1
  %.not = icmp eq i64 %130, 9223372036854775807
  br i1 %.not, label %131, label %.preheader

131:                                              ; preds = %124
  ret void
}

attributes #0 = { mustprogress nocallback nofree nosync nounwind willreturn }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
