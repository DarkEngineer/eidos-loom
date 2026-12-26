namespace EidosLoom.Gpu;

/// <summary>
/// Hand-written PTX kernel sources. PTX is TEXT — the user-installed NVIDIA driver
/// JIT-compiles it at module load, so EidosLoom bundles no native binaries and needs no
/// CUDA toolkit. .version/.target are deliberately conservative (PTX ISA 7.0 / sm_60):
/// any driver from 2020 onward JIT-compiles it for newer architectures.
/// </summary>
internal static class PtxSources
{
    /// <summary>
    /// sgemm_f32_nn — C[M,N] = A[M,K] · B[K,N], all row-major fp32, one thread per output
    /// element with a serial k-loop. The correctness reference and the small-size path; the
    /// shared-memory tiled variant (SgemmF32NnTiled) covers larger problems. Parameters:
    /// pointers A, B, C (u64), then M, N, K (u32).
    /// </summary>
    public const string SgemmF32Nn = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry sgemm_f32_nn(
    .param .u64 paramA,
    .param .u64 paramB,
    .param .u64 paramC,
    .param .u32 paramM,
    .param .u32 paramN,
    .param .u32 paramK)
{
    .reg .u32   %r<16>;
    .reg .u64   %rd<10>;
    .reg .f32   %f<4>;
    .reg .pred  %p<2>;

    // tid = blockIdx.x * blockDim.x + threadIdx.x
    mov.u32     %r0, %ntid.x;
    mov.u32     %r1, %ctaid.x;
    mov.u32     %r2, %tid.x;
    mad.lo.u32  %r2, %r1, %r0, %r2;

    // bounds: tid >= M*N -> exit
    ld.param.u32    %r3, [paramN];
    ld.param.u32    %r4, [paramM];
    mul.lo.u32      %r5, %r4, %r3;
    setp.ge.u32     %p0, %r2, %r5;
    @%p0            bra L_exit;

    // row = tid / N ; col = tid % N
    div.u32         %r6, %r2, %r3;
    rem.u32         %r7, %r2, %r3;

    // aCursor = paramA + row * K * 4
    ld.param.u64    %rd0, [paramA];
    cvt.u64.u32     %rd1, %r6;
    ld.param.u32    %r8, [paramK];
    mov.u32         %r9, 4;
    mul.wide.u32    %rd2, %r8, %r9;
    mul.lo.u64      %rd1, %rd1, %rd2;
    add.u64         %rd0, %rd0, %rd1;

    // bCursor = paramB + col * 4 ; bStride = N * 4 ; oneFloat = 4
    ld.param.u64    %rd3, [paramB];
    mul.wide.u32    %rd5, %r7, %r9;
    add.u64         %rd3, %rd3, %rd5;
    mul.wide.u32    %rd6, %r3, %r9;
    mov.u64         %rd8, 4;

    // acc = 0 ; k = 0
    mov.f32         %f0, 0f00000000;
    mov.u32         %r10, 0;

L_loop:
    setp.ge.u32     %p0, %r10, %r8;
    @%p0            bra L_done;
    ld.global.f32   %f1, [%rd0];
    ld.global.f32   %f2, [%rd3];
    fma.rn.f32      %f0, %f1, %f2, %f0;
    add.u64         %rd0, %rd0, %rd8;
    add.u64         %rd3, %rd3, %rd6;
    add.u32         %r10, %r10, 1;
    bra             L_loop;

L_done:
    // paramC[tid] = acc  (C row-major M*N -> linear index equals tid)
    ld.param.u64    %rd7, [paramC];
    mul.wide.u32    %rd4, %r2, %r9;
    add.u64         %rd7, %rd7, %rd4;
    st.global.f32   [%rd7], %f0;

L_exit:
    ret;
}
""";

    /// <summary>
    /// sgemm_f32_nn_tiled — C[M,N] = A[M,K] · B[K,N], row-major fp32, shared-memory tiled:
    /// 32x32 output tiles per block (16x16 threads, 2x2 outputs each), K stepped by 16.
    /// Classic structure: stage A/B tiles into shared memory, register-blocked 2x2 micro-tile,
    /// barriers around the inner K loop. Boundary tiles are zero-filled, so M/N/K need not be
    /// tile multiples. Launched with grid (ceil(N/32), ceil(M/32)) and 256 threads (1D block;
    /// ty/tx derived from %tid.x). Parameters: pointers A, B, C (u64), then M, N, K (u32).
    /// </summary>
    public const string SgemmF32NnTiled = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry sgemm_f32_nn_tiled(
    .param .u64 paramA,
    .param .u64 paramB,
    .param .u64 paramC,
    .param .u32 paramM,
    .param .u32 paramN,
    .param .u32 paramK)
{
    .shared .align 4 .f32 tileA[512]; // [32][16]: A rows x K-step
    .shared .align 4 .f32 tileB[512]; // [16][32]: K-step x B cols

    .reg .pred  %p<6>;
    .reg .u32   %r<34>;
    .reg .f32   %f<14>;
    .reg .u64   %rd<10>;

    ld.param.u64 %rd1, [paramA];
    ld.param.u64 %rd2, [paramB];
    ld.param.u64 %rd3, [paramC];
    ld.param.u32 %r1, [paramM];
    ld.param.u32 %r3, [paramN];
    ld.param.u32 %r2, [paramK];

    mov.u32 %r4, %tid.x;       // 0..255 (1D launch)
    shr.u32 %r5, %r4, 4;       // ty = 0..15
    and.b32 %r4, %r4, 15;      // tx = 0..15
    mov.u32 %r6, %ctaid.x;     // bx: N tile
    mov.u32 %r7, %ctaid.y;     // by: M tile

    shl.b32 %r8, %r6, 5;
    add.u32 %r8, %r8, %r4;     // col0 = bx*32 + tx
    add.u32 %r9, %r8, 16;      // col1 = col0 + 16
    shl.b32 %r10, %r7, 5;
    add.u32 %r10, %r10, %r5;   // row0 = by*32 + ty
    add.u32 %r11, %r10, 16;    // row1 = row0 + 16

    mov.u32 %r21, tileA;
    mov.u32 %r22, tileB;

    // Precomputed shared-store offsets
    shl.b32 %r12, %r5, 4;
    add.u32 %r12, %r12, %r4;
    shl.b32 %r13, %r12, 2;      // offA0 = (ty*16 + tx)*4
    add.u32 %r14, %r13, 1024;   // offA1 = offA0 + 256*4 (row + 16)

    shl.b32 %r15, %r5, 5;
    add.u32 %r15, %r15, %r4;
    shl.b32 %r16, %r15, 2;      // offB0 = (ty*32 + tx)*4
    add.u32 %r17, %r16, 64;     // offB1 = offB0 + 16*4 (col + 16)

    mov.f32 %f1, 0f00000000;    // c00
    mov.f32 %f2, 0f00000000;    // c01
    mov.f32 %f3, 0f00000000;    // c10
    mov.f32 %f4, 0f00000000;    // c11

    mov.u32 %r18, 0;            // t: K-tile cursor

T_LOOP:
    setp.ge.u32 %p1, %r18, %r2;
    @%p1 bra T_DONE;

    add.u32 %r19, %r18, %r4;    // a_col = t + tx
    setp.lt.u32 %p3, %r19, %r2;

    // A[row0, t+tx] -> tileA[ty][tx] (zero-filled out of bounds)
    setp.lt.u32 %p2, %r10, %r1;
    and.pred %p2, %p2, %p3;
    mov.f32 %f5, 0f00000000;
    @!%p2 bra S_A0;
    mad.lo.u32 %r20, %r10, %r2, %r19;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f5, [%rd5];
S_A0:
    add.u32 %r23, %r21, %r13;
    st.shared.f32 [%r23], %f5;

    // A[row1, t+tx] -> tileA[ty+16][tx]
    setp.lt.u32 %p2, %r11, %r1;
    and.pred %p2, %p2, %p3;
    mov.f32 %f6, 0f00000000;
    @!%p2 bra S_A1;
    mad.lo.u32 %r20, %r11, %r2, %r19;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f6, [%rd5];
S_A1:
    add.u32 %r23, %r21, %r14;
    st.shared.f32 [%r23], %f6;

    // B[t+ty, col0] -> tileB[ty][tx]
    add.u32 %r24, %r18, %r5;    // b_row = t + ty
    setp.lt.u32 %p4, %r24, %r2;
    setp.lt.u32 %p2, %r8, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f7, 0f00000000;
    @!%p2 bra S_B0;
    mad.lo.u32 %r20, %r24, %r3, %r8;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f7, [%rd5];
S_B0:
    add.u32 %r23, %r22, %r16;
    st.shared.f32 [%r23], %f7;

    // B[t+ty, col1] -> tileB[ty][tx+16]
    setp.lt.u32 %p2, %r9, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f8, 0f00000000;
    @!%p2 bra S_B1;
    mad.lo.u32 %r20, %r24, %r3, %r9;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f8, [%rd5];
S_B1:
    add.u32 %r23, %r22, %r17;
    st.shared.f32 [%r23], %f8;

    bar.sync 0;

    // Inner K loop: k = 0..15 (zero-padded tail costs nothing)
    mov.u32 %r25, 0;
K_LOOP:
    setp.ge.u32 %p1, %r25, 16;
    @%p1 bra K_DONE;

    // a0 = tileA[ty][k], a1 = tileA[ty+16][k]
    shl.b32 %r26, %r5, 4;
    add.u32 %r26, %r26, %r25;
    shl.b32 %r26, %r26, 2;
    add.u32 %r27, %r21, %r26;
    ld.shared.f32 %f9, [%r27];
    add.u32 %r27, %r27, 1024;
    ld.shared.f32 %f10, [%r27];

    // b0 = tileB[k][tx], b1 = tileB[k][tx+16]
    shl.b32 %r28, %r25, 5;
    add.u32 %r28, %r28, %r4;
    shl.b32 %r28, %r28, 2;
    add.u32 %r29, %r22, %r28;
    ld.shared.f32 %f11, [%r29];
    add.u32 %r29, %r29, 64;
    ld.shared.f32 %f12, [%r29];

    fma.rn.f32 %f1, %f9, %f11, %f1;
    fma.rn.f32 %f2, %f9, %f12, %f2;
    fma.rn.f32 %f3, %f10, %f11, %f3;
    fma.rn.f32 %f4, %f10, %f12, %f4;

    add.u32 %r25, %r25, 1;
    bra K_LOOP;
K_DONE:
    bar.sync 0;
    add.u32 %r18, %r18, 16;
    bra T_LOOP;
T_DONE:
    setp.lt.u32 %p2, %r10, %r1;   // row0 < M
    setp.lt.u32 %p3, %r11, %r1;   // row1 < M
    setp.lt.u32 %p4, %r8, %r3;    // col0 < N
    setp.lt.u32 %p5, %r9, %r3;    // col1 < N

    and.pred %p1, %p2, %p4;
    @!%p1 bra ST01;
    mad.lo.u32 %r30, %r10, %r3, %r8;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f1;
ST01:
    and.pred %p1, %p2, %p5;
    @!%p1 bra ST10;
    mad.lo.u32 %r30, %r10, %r3, %r9;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f2;
ST10:
    and.pred %p1, %p3, %p4;
    @!%p1 bra ST11;
    mad.lo.u32 %r30, %r11, %r3, %r8;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f3;
ST11:
    and.pred %p1, %p3, %p5;
    @!%p1 bra EXIT;
    mad.lo.u32 %r30, %r11, %r3, %r9;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f4;
EXIT:
    ret;
}
""";

    /// <summary>
    /// sgemm_f32_nn_batched — the tiled kernel with a grid-z batch index: `batch`
    /// independent C[M,N] = A[M,K] · B[K,N] problems packed contiguously
    /// (A [batch,M,K], B [batch,K,N], C [batch,M,N], row-major fp32). Strides
    /// are derived in-kernel from M/N/K (byte strides fit u32 for any practical
    /// matrix size), so the parameter layout stays identical to the single GEMM.
    /// Launched with grid (ceil(N/32), ceil(M/32), batch) and 256 threads.
    /// </summary>
    public const string SgemmF32NnBatched = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry sgemm_f32_nn_batched(
    .param .u64 paramA,
    .param .u64 paramB,
    .param .u64 paramC,
    .param .u32 paramM,
    .param .u32 paramN,
    .param .u32 paramK)
{
    .shared .align 4 .f32 tileA[512]; // [32][16]: A rows x K-step
    .shared .align 4 .f32 tileB[512]; // [16][32]: K-step x B cols

    .reg .pred  %p<6>;
    .reg .u32   %r<34>;
    .reg .f32   %f<14>;
    .reg .u64   %rd<10>;

    ld.param.u64 %rd1, [paramA];
    ld.param.u64 %rd2, [paramB];
    ld.param.u64 %rd3, [paramC];
    ld.param.u32 %r1, [paramM];
    ld.param.u32 %r3, [paramN];
    ld.param.u32 %r2, [paramK];

    // Strided-batch offsets: A [batch,M,K], B [batch,K,N], C [batch,M,N]
    // contiguous; strides derived from M/N/K, batch index from %ctaid.z.
    mov.u32 %r31, %ctaid.z;
    mul.lo.u32 %r32, %r1, %r2;       // strideA = M*K
    mul.lo.u32 %r32, %r32, 4;        // ... in bytes
    mul.wide.u32 %rd4, %r31, %r32;   // z * strideA (u64)
    add.u64 %rd1, %rd1, %rd4;
    mul.lo.u32 %r32, %r2, %r3;       // strideB = K*N
    mul.lo.u32 %r32, %r32, 4;
    mul.wide.u32 %rd4, %r31, %r32;
    add.u64 %rd2, %rd2, %rd4;
    mul.lo.u32 %r32, %r1, %r3;       // strideC = M*N
    mul.lo.u32 %r32, %r32, 4;
    mul.wide.u32 %rd4, %r31, %r32;
    add.u64 %rd3, %rd3, %rd4;

    mov.u32 %r4, %tid.x;       // 0..255 (1D launch)
    shr.u32 %r5, %r4, 4;       // ty = 0..15
    and.b32 %r4, %r4, 15;      // tx = 0..15
    mov.u32 %r6, %ctaid.x;     // bx: N tile
    mov.u32 %r7, %ctaid.y;     // by: M tile

    shl.b32 %r8, %r6, 5;
    add.u32 %r8, %r8, %r4;     // col0 = bx*32 + tx
    add.u32 %r9, %r8, 16;      // col1 = col0 + 16
    shl.b32 %r10, %r7, 5;
    add.u32 %r10, %r10, %r5;   // row0 = by*32 + ty
    add.u32 %r11, %r10, 16;    // row1 = row0 + 16

    mov.u32 %r21, tileA;
    mov.u32 %r22, tileB;

    // Precomputed shared-store offsets
    shl.b32 %r12, %r5, 4;
    add.u32 %r12, %r12, %r4;
    shl.b32 %r13, %r12, 2;      // offA0 = (ty*16 + tx)*4
    add.u32 %r14, %r13, 1024;   // offA1 = offA0 + 256*4 (row + 16)

    shl.b32 %r15, %r5, 5;
    add.u32 %r15, %r15, %r4;
    shl.b32 %r16, %r15, 2;      // offB0 = (ty*32 + tx)*4
    add.u32 %r17, %r16, 64;     // offB1 = offB0 + 16*4 (col + 16)

    mov.f32 %f1, 0f00000000;    // c00
    mov.f32 %f2, 0f00000000;    // c01
    mov.f32 %f3, 0f00000000;    // c10
    mov.f32 %f4, 0f00000000;    // c11

    mov.u32 %r18, 0;            // t: K-tile cursor

T_LOOP:
    setp.ge.u32 %p1, %r18, %r2;
    @%p1 bra T_DONE;

    add.u32 %r19, %r18, %r4;    // a_col = t + tx
    setp.lt.u32 %p3, %r19, %r2;

    // A[row0, t+tx] -> tileA[ty][tx] (zero-filled out of bounds)
    setp.lt.u32 %p2, %r10, %r1;
    and.pred %p2, %p2, %p3;
    mov.f32 %f5, 0f00000000;
    @!%p2 bra S_A0;
    mad.lo.u32 %r20, %r10, %r2, %r19;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f5, [%rd5];
S_A0:
    add.u32 %r23, %r21, %r13;
    st.shared.f32 [%r23], %f5;

    // A[row1, t+tx] -> tileA[ty+16][tx]
    setp.lt.u32 %p2, %r11, %r1;
    and.pred %p2, %p2, %p3;
    mov.f32 %f6, 0f00000000;
    @!%p2 bra S_A1;
    mad.lo.u32 %r20, %r11, %r2, %r19;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f6, [%rd5];
S_A1:
    add.u32 %r23, %r21, %r14;
    st.shared.f32 [%r23], %f6;

    // B[t+ty, col0] -> tileB[ty][tx]
    add.u32 %r24, %r18, %r5;    // b_row = t + ty
    setp.lt.u32 %p4, %r24, %r2;
    setp.lt.u32 %p2, %r8, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f7, 0f00000000;
    @!%p2 bra S_B0;
    mad.lo.u32 %r20, %r24, %r3, %r8;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f7, [%rd5];
S_B0:
    add.u32 %r23, %r22, %r16;
    st.shared.f32 [%r23], %f7;

    // B[t+ty, col1] -> tileB[ty][tx+16]
    setp.lt.u32 %p2, %r9, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f8, 0f00000000;
    @!%p2 bra S_B1;
    mad.lo.u32 %r20, %r24, %r3, %r9;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f8, [%rd5];
S_B1:
    add.u32 %r23, %r22, %r17;
    st.shared.f32 [%r23], %f8;

    bar.sync 0;

    // Inner K loop: k = 0..15 (zero-padded tail costs nothing)
    mov.u32 %r25, 0;
K_LOOP:
    setp.ge.u32 %p1, %r25, 16;
    @%p1 bra K_DONE;

    // a0 = tileA[ty][k], a1 = tileA[ty+16][k]
    shl.b32 %r26, %r5, 4;
    add.u32 %r26, %r26, %r25;
    shl.b32 %r26, %r26, 2;
    add.u32 %r27, %r21, %r26;
    ld.shared.f32 %f9, [%r27];
    add.u32 %r27, %r27, 1024;
    ld.shared.f32 %f10, [%r27];

    // b0 = tileB[k][tx], b1 = tileB[k][tx+16]
    shl.b32 %r28, %r25, 5;
    add.u32 %r28, %r28, %r4;
    shl.b32 %r28, %r28, 2;
    add.u32 %r29, %r22, %r28;
    ld.shared.f32 %f11, [%r29];
    add.u32 %r29, %r29, 64;
    ld.shared.f32 %f12, [%r29];

    fma.rn.f32 %f1, %f9, %f11, %f1;
    fma.rn.f32 %f2, %f9, %f12, %f2;
    fma.rn.f32 %f3, %f10, %f11, %f3;
    fma.rn.f32 %f4, %f10, %f12, %f4;

    add.u32 %r25, %r25, 1;
    bra K_LOOP;
K_DONE:
    bar.sync 0;
    add.u32 %r18, %r18, 16;
    bra T_LOOP;
T_DONE:
    setp.lt.u32 %p2, %r10, %r1;   // row0 < M
    setp.lt.u32 %p3, %r11, %r1;   // row1 < M
    setp.lt.u32 %p4, %r8, %r3;    // col0 < N
    setp.lt.u32 %p5, %r9, %r3;    // col1 < N

    and.pred %p1, %p2, %p4;
    @!%p1 bra ST01;
    mad.lo.u32 %r30, %r10, %r3, %r8;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f1;
ST01:
    and.pred %p1, %p2, %p5;
    @!%p1 bra ST10;
    mad.lo.u32 %r30, %r10, %r3, %r9;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f2;
ST10:
    and.pred %p1, %p3, %p4;
    @!%p1 bra ST11;
    mad.lo.u32 %r30, %r11, %r3, %r8;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f3;
ST11:
    and.pred %p1, %p3, %p5;
    @!%p1 bra EXIT;
    mad.lo.u32 %r30, %r11, %r3, %r9;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f4;
EXIT:
    ret;
}
""";
}