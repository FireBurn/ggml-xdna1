; ModuleID = '/home/fireburn/ggml-xdna1/kernels-mt/gemm_384x256x64/main_core_0_2.peano-compat.ll'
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

.preheader:                                       ; preds = %0, %64
  %1 = phi i64 [ 0, %0 ], [ %65, %64 ]
  br label %2

2:                                                ; preds = %.preheader, %2
  %3 = phi i64 [ 0, %.preheader ], [ %62, %2 ]
  tail call void @llvm.aie2.acquire(i32 52, i32 -1)
  %4 = load i32, ptr @_anonymous0, align 4
  %cond = icmp eq i32 %4, 1
  %spec.select = select i1 %cond, ptr @out_c0_buff_1, ptr @out_c0_buff_0
  tail call void @zero_i32(ptr nonnull %spec.select)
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
  %cond1.1 = icmp eq i32 %18, 1
  %spec.select4.1 = select i1 %cond1.1, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %19 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2.1 = icmp eq i32 %19, 1
  %20 = select i1 %cond2.1, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4.1, ptr nonnull %20, ptr nonnull %spec.select)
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
  tail call void @llvm.aie2.acquire(i32 49, i32 -1)
  %44 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %cond1.3 = icmp eq i32 %44, 1
  %spec.select4.3 = select i1 %cond1.3, ptr @in_a0_cons_buff_1, ptr @in_a0_cons_buff_0
  tail call void @llvm.aie2.acquire(i32 51, i32 -1)
  %45 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %cond2.3 = icmp eq i32 %45, 1
  %46 = select i1 %cond2.3, ptr @in_b0_l1_cons_buff_1, ptr @in_b0_l1_cons_buff_0
  tail call void @"2d51a4dc_matmul_i8_i32"(ptr nonnull %spec.select4.3, ptr nonnull %46, ptr nonnull %spec.select)
  tail call void @llvm.aie2.release(i32 48, i32 1)
  %47 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  %48 = add i32 %47, 1
  %49 = icmp sgt i32 %48, 1
  %50 = add i32 %47, -1
  %51 = select i1 %49, i32 %50, i32 %48
  store i32 %51, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 4), align 4
  tail call void @llvm.aie2.release(i32 50, i32 1)
  %52 = load i32, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  %53 = add i32 %52, 1
  %54 = icmp sgt i32 %53, 1
  %55 = add i32 %52, -1
  %56 = select i1 %54, i32 %55, i32 %53
  store i32 %56, ptr getelementptr inbounds nuw (i8, ptr @_anonymous0, i20 8), align 4
  tail call void @llvm.aie2.release(i32 53, i32 1)
  %57 = load i32, ptr @_anonymous0, align 4
  %58 = add i32 %57, 1
  %59 = icmp sgt i32 %58, 1
  %60 = add i32 %57, -1
  %61 = select i1 %59, i32 %60, i32 %58
  store i32 %61, ptr @_anonymous0, align 4
  %62 = add nuw nsw i64 %3, 1
  %63 = icmp samesign ult i64 %3, 5
  br i1 %63, label %2, label %64

64:                                               ; preds = %2
  %65 = add nuw nsw i64 %1, 1
  %.not = icmp eq i64 %65, 9223372036854775807
  br i1 %.not, label %66, label %.preheader

66:                                               ; preds = %64
  ret void
}

attributes #0 = { mustprogress nocallback nofree nosync nounwind willreturn }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
