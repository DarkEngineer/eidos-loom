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

    /// <summary>
    /// ln_f32 — LayerNorm per row: y = (x - mean) / sqrt(var + eps) [* weight (+ bias)].
    /// One block (256 threads) per row; a shared-memory tree reduction computes the row sum
    /// then the sum of squared deviations; threads stride the row so any dim works. A null
    /// weight/bias pointer means "no affine parameter". Parameters: pointers x, y, w, b (u64),
    /// then dim (u32) and eps (f32). The bar.sync of each reduction round sits at the
    /// reconvergence point so threads that skip the combine still reach the block barrier.
    /// </summary>
    public const string LnF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry ln_f32(
    .param .u64 paramX,
    .param .u64 paramY,
    .param .u64 paramW,
    .param .u64 paramB,
    .param .u32 paramDim,
    .param .f32 paramEps)
{
    .shared .align 4 .f32 red[256];

    .reg .pred %p<8>;
    .reg .u32  %r<24>;
    .reg .f32  %f<24>;
    .reg .u64  %rd<12>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramY];
    ld.param.u64 %rd3, [paramW];
    ld.param.u64 %rd4, [paramB];
    ld.param.u32 %r1, [paramDim];
    ld.param.f32 %f1, [paramEps];

    mov.u32 %r2, %ctaid.x;          // row
    mov.u32 %r3, %tid.x;            // 0..255
    mul.lo.u32 %r4, %r2, %r1;       // row * dim
    mov.u32 %r16, red;              // shared base
    mov.u64 %rd9, 0;
    setp.eq.u64 %p3, %rd3, %rd9;    // weight null?
    setp.eq.u64 %p4, %rd4, %rd9;    // bias null?

    // ---- phase 1: row sum ----
    mov.f32 %f2, 0f00000000;
    mov.u32 %r5, %r3;
SUM_LOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra SUM_DONE;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    add.f32 %f2, %f2, %f3;
    add.u32 %r5, %r5, 256;
    bra SUM_LOOP;
SUM_DONE:
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r16, %r7;
    st.shared.f32 [%r8], %f2;
    bar.sync 0;
    mov.u32 %r9, 128;
RED_SUM:
    setp.ge.u32 %p2, %r3, %r9;
    @%p2 bra RED_SUM_SKIP;
    shl.b32 %r7, %r3, 2;
    add.u32 %r10, %r16, %r7;
    add.u32 %r11, %r3, %r9;
    shl.b32 %r12, %r11, 2;
    add.u32 %r13, %r16, %r12;
    ld.shared.f32 %f3, [%r10];
    ld.shared.f32 %f4, [%r13];
    add.f32 %f3, %f3, %f4;
    st.shared.f32 [%r10], %f3;
RED_SUM_SKIP:
    bar.sync 0;
    shr.u32 %r9, %r9, 1;
    setp.gt.u32 %p5, %r9, 0;
    @%p5 bra RED_SUM;
    ld.shared.f32 %f5, [%r16];      // total sum
    bar.sync 0;

    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f7, %f5, %f6;       // mean

    // ---- phase 2: sum of squared deviations ----
    mov.f32 %f8, 0f00000000;
    mov.u32 %r5, %r3;
SQ_LOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra SQ_DONE;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f9, [%rd6];
    sub.f32 %f10, %f9, %f7;
    fma.rn.f32 %f8, %f10, %f10, %f8;
    add.u32 %r5, %r5, 256;
    bra SQ_LOOP;
SQ_DONE:
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r16, %r7;
    st.shared.f32 [%r8], %f8;
    bar.sync 0;
    mov.u32 %r9, 128;
RED_SQ:
    setp.ge.u32 %p2, %r3, %r9;
    @%p2 bra RED_SQ_SKIP;
    shl.b32 %r7, %r3, 2;
    add.u32 %r10, %r16, %r7;
    add.u32 %r11, %r3, %r9;
    shl.b32 %r12, %r11, 2;
    add.u32 %r13, %r16, %r12;
    ld.shared.f32 %f3, [%r10];
    ld.shared.f32 %f4, [%r13];
    add.f32 %f3, %f3, %f4;
    st.shared.f32 [%r10], %f3;
RED_SQ_SKIP:
    bar.sync 0;
    shr.u32 %r9, %r9, 1;
    setp.gt.u32 %p5, %r9, 0;
    @%p5 bra RED_SQ;
    ld.shared.f32 %f11, [%r16];     // total sumsq
    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f12, %f11, %f6;     // variance
    add.f32 %f13, %f12, %f1;        // + eps
    sqrt.rn.f32 %f14, %f13;
    mov.f32 %f15, 0f3F800000;
    div.rn.f32 %f16, %f15, %f14;    // inv

    // ---- phase 3: normalize ----
    mov.u32 %r5, %r3;
NORM_LOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra NORM_DONE;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;       // &x[t]
    ld.global.f32 %f9, [%rd6];
    sub.f32 %f10, %f9, %f7;         // x - mean
    mul.f32 %f10, %f10, %f16;       // * inv
    @%p3 bra NORM_NO_W;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f11, [%rd8];
    mul.f32 %f10, %f10, %f11;
NORM_NO_W:
    @%p4 bra NORM_NO_B;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.f32 %f11, [%rd8];
    add.f32 %f10, %f10, %f11;
NORM_NO_B:
    add.u64 %rd6, %rd2, %rd5;       // &y[t]
    st.global.f32 [%rd6], %f10;
    add.u32 %r5, %r5, 256;
    bra NORM_LOOP;
NORM_DONE:
    ret;
}
""";

    /// <summary>
    /// rmsnorm_f32 — RmsNorm per row: y = x / sqrt(mean(x^2) + eps) [* weight], no centering.
    /// One block (256 threads) per row; a single shared-memory tree reduction computes the sum
    /// of squares. A null weight pointer means "no affine parameter". Parameters: pointers
    /// x, y, w (u64), then dim (u32) and eps (f32).
    /// </summary>
    public const string RmsNormF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry rmsnorm_f32(
    .param .u64 paramX,
    .param .u64 paramY,
    .param .u64 paramW,
    .param .u32 paramDim,
    .param .f32 paramEps)
{
    .shared .align 4 .f32 red[256];

    .reg .pred %p<6>;
    .reg .u32  %r<20>;
    .reg .f32  %f<20>;
    .reg .u64  %rd<10>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramY];
    ld.param.u64 %rd3, [paramW];
    ld.param.u32 %r1, [paramDim];
    ld.param.f32 %f1, [paramEps];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mul.lo.u32 %r4, %r2, %r1;
    mov.u32 %r16, red;
    mov.u64 %rd9, 0;
    setp.eq.u64 %p3, %rd3, %rd9;    // weight null?

    // ---- sum of squares ----
    mov.f32 %f2, 0f00000000;
    mov.u32 %r5, %r3;
SQ_LOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra SQ_DONE;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r5, %r5, 256;
    bra SQ_LOOP;
SQ_DONE:
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r16, %r7;
    st.shared.f32 [%r8], %f2;
    bar.sync 0;
    mov.u32 %r9, 128;
RED_SQ:
    setp.ge.u32 %p2, %r3, %r9;
    @%p2 bra RED_SQ_SKIP;
    shl.b32 %r7, %r3, 2;
    add.u32 %r10, %r16, %r7;
    add.u32 %r11, %r3, %r9;
    shl.b32 %r12, %r11, 2;
    add.u32 %r13, %r16, %r12;
    ld.shared.f32 %f3, [%r10];
    ld.shared.f32 %f4, [%r13];
    add.f32 %f3, %f3, %f4;
    st.shared.f32 [%r10], %f3;
RED_SQ_SKIP:
    bar.sync 0;
    shr.u32 %r9, %r9, 1;
    setp.gt.u32 %p5, %r9, 0;
    @%p5 bra RED_SQ;
    ld.shared.f32 %f5, [%r16];      // total sumsq
    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f7, %f5, %f6;       // sumsq / dim
    add.f32 %f8, %f7, %f1;          // + eps
    sqrt.rn.f32 %f9, %f8;
    mov.f32 %f10, 0f3F800000;
    div.rn.f32 %f11, %f10, %f9;     // inv

    // ---- normalize ----
    mov.u32 %r5, %r3;
NORM_LOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra NORM_DONE;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    mul.f32 %f4, %f3, %f11;         // x * inv
    @%p3 bra NORM_NO_W;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f5, [%rd8];
    mul.f32 %f4, %f4, %f5;
NORM_NO_W:
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f4;
    add.u32 %r5, %r5, 256;
    bra NORM_LOOP;
NORM_DONE:
    ret;
}
""";

    /// <summary>
    /// softmax_rows_f32 — numerically stable row softmax (row max subtracted before exp),
    /// matching the managed ActivationOps.SoftmaxRows. One block (256 threads) per row;
    /// -inf inputs map to 0 after exp (ex2.approx of -inf), so additive masks need no
    /// special handling. exp is ex2.approx.f32((x - max) * log2e). Parameters: pointers
    /// x, y (u64), then dim (u32).
    /// </summary>
    public const string SoftmaxRowsF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry softmax_rows_f32(
    .param .u64 paramX,
    .param .u64 paramY,
    .param .u32 paramDim)
{
    .shared .align 4 .f32 red[256];

    .reg .pred %p<6>;
    .reg .u32  %r<20>;
    .reg .f32  %f<16>;
    .reg .u64  %rd<10>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramY];
    ld.param.u32 %r1, [paramDim];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mul.lo.u32 %r4, %r2, %r1;
    mov.u32 %r16, red;

    // ---- phase 1: row max ----
    mov.f32 %f1, 0fFF800000;        // -inf
    mov.u32 %r5, %r3;
MAX_LOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra MAX_DONE;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    max.f32 %f1, %f1, %f2;
    add.u32 %r5, %r5, 256;
    bra MAX_LOOP;
MAX_DONE:
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r16, %r7;
    st.shared.f32 [%r8], %f1;
    bar.sync 0;
    mov.u32 %r9, 128;
RED_MAX:
    setp.ge.u32 %p2, %r3, %r9;
    @%p2 bra RED_MAX_SKIP;
    shl.b32 %r7, %r3, 2;
    add.u32 %r10, %r16, %r7;
    add.u32 %r11, %r3, %r9;
    shl.b32 %r12, %r11, 2;
    add.u32 %r13, %r16, %r12;
    ld.shared.f32 %f2, [%r10];
    ld.shared.f32 %f3, [%r13];
    max.f32 %f2, %f2, %f3;
    st.shared.f32 [%r10], %f2;
RED_MAX_SKIP:
    bar.sync 0;
    shr.u32 %r9, %r9, 1;
    setp.gt.u32 %p4, %r9, 0;
    @%p4 bra RED_MAX;
    ld.shared.f32 %f4, [%r16];      // row max
    bar.sync 0;

    // ---- phase 2: sum of exp(x - max) ----
    mov.f32 %f5, 0f00000000;
    mov.u32 %r5, %r3;
SUM_LOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra SUM_DONE;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    sub.f32 %f3, %f2, %f4;          // x - max
    mul.f32 %f3, %f3, 0f3FB8AA3B;   // * log2e
    ex2.approx.f32 %f6, %f3;        // exp(x - max)
    add.f32 %f5, %f5, %f6;
    add.u32 %r5, %r5, 256;
    bra SUM_LOOP;
SUM_DONE:
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r16, %r7;
    st.shared.f32 [%r8], %f5;
    bar.sync 0;
    mov.u32 %r9, 128;
RED_SUM:
    setp.ge.u32 %p2, %r3, %r9;
    @%p2 bra RED_SUM_SKIP;
    shl.b32 %r7, %r3, 2;
    add.u32 %r10, %r16, %r7;
    add.u32 %r11, %r3, %r9;
    shl.b32 %r12, %r11, 2;
    add.u32 %r13, %r16, %r12;
    ld.shared.f32 %f2, [%r10];
    ld.shared.f32 %f3, [%r13];
    add.f32 %f2, %f2, %f3;
    st.shared.f32 [%r10], %f2;
RED_SUM_SKIP:
    bar.sync 0;
    shr.u32 %r9, %r9, 1;
    setp.gt.u32 %p4, %r9, 0;
    @%p4 bra RED_SUM;
    ld.shared.f32 %f7, [%r16];      // sum
    mov.f32 %f8, 0f3F800000;
    div.rn.f32 %f8, %f8, %f7;       // inv = 1 / sum

    // ---- phase 3: y = exp(x - max) * inv ----
    mov.u32 %r5, %r3;
OUT_LOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra OUT_DONE;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    sub.f32 %f3, %f2, %f4;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f6, %f3;
    mul.f32 %f6, %f6, %f8;
    add.u64 %rd7, %rd2, %rd5;
    st.global.f32 [%rd7], %f6;
    add.u32 %r5, %r5, 256;
    bra OUT_LOOP;
OUT_DONE:
    ret;
}
""";

    /// <summary>
    /// gelu_f32 — exact GELU: y = 0.5 * x * (1 + erf(x / sqrt(2))), elementwise (one thread
    /// per element). erf is the Abramowitz-Stegun 7.1.26 approximation with odd symmetry, the
    /// same form the managed ActivationOps.Erf uses; exp is ex2.approx.f32. All fma operands
    /// are registers (no immediate-fma). Parameters: pointers x, y (u64), then count (u32);
    /// grid = ceil(count / 256).
    /// </summary>
    public const string GeluF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry gelu_f32(
    .param .u64 paramX,
    .param .u64 paramY,
    .param .u32 paramCount)
{
    .reg .pred %p<4>;
    .reg .u32  %r<10>;
    .reg .f32  %f<24>;
    .reg .u64  %rd<6>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramY];
    ld.param.u32 %r1, [paramCount];

    mov.u32 %r2, %ctaid.x;
    shl.b32 %r2, %r2, 8;            // * 256
    mov.u32 %r3, %tid.x;
    add.u32 %r4, %r2, %r3;          // idx
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra EXIT;

    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];      // x

    abs.f32 %f2, %f1;               // |x|
    mul.f32 %f2, %f2, 0f3F3504F3;   // az = |x| * (1/sqrt(2)) — the erf argument magnitude
    mov.f32 %f3, 0f3F800000;        // sign = 1.0
    setp.lt.f32 %p2, %f1, 0f00000000;
    @%p2 mov.f32 %f3, 0fBF800000;   // sign = -1.0 when x < 0

    // t = 1 / (1 + P*az)
    mov.f32 %f16, 0f3EA7BA05;       // P
    mov.f32 %f17, 0f3F800000;       // 1.0
    fma.rn.f32 %f4, %f16, %f2, %f17;
    div.rn.f32 %f5, %f17, %f4;      // t

    // poly = t*(A1 + t*(A2 + t*(A3 + t*(A4 + t*A5))))  — Horner
    mov.f32 %f6, 0f3F87DC22;        // A5
    mov.f32 %f18, 0fBFBA00E3;       // A4
    fma.rn.f32 %f6, %f5, %f6, %f18;
    mov.f32 %f18, 0f3FB5F0E3;       // A3
    fma.rn.f32 %f6, %f5, %f6, %f18;
    mov.f32 %f18, 0fBE91A98E;       // A2
    fma.rn.f32 %f6, %f5, %f6, %f18;
    mov.f32 %f18, 0f3E827906;       // A1
    fma.rn.f32 %f6, %f5, %f6, %f18;
    mul.f32 %f7, %f5, %f6;          // poly = t * h

    // e = 1 - poly * exp(-az*az)
    mul.f32 %f8, %f2, %f2;          // az^2
    neg.f32 %f8, %f8;               // -az^2
    mov.f32 %f19, 0f3FB8AA3B;       // log2e
    mul.f32 %f8, %f8, %f19;
    ex2.approx.f32 %f9, %f8;        // exp(-az^2)
    neg.f32 %f10, %f7;              // -poly
    fma.rn.f32 %f11, %f10, %f9, %f17;

    // erf = sign * e
    mul.f32 %f12, %f3, %f11;

    // y = (0.5 * x) * (1 + erf)
    mov.f32 %f13, 0f3F000000;       // 0.5
    mul.f32 %f14, %f13, %f1;
    add.f32 %f15, %f12, %f17;       // 1 + erf
    mul.f32 %f16, %f14, %f15;       // y

    add.u64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f16;
EXIT:
    ret;
}
""";

    // -----------------------------------------------------------------------
    // embedding_gather (Chunk L): y[i, d] = table[ids[i], d] — the code/token
    // embedding gather (DenseOps.Embedding). One block per output row (grid =
    // outRows); the block's threads stride the row so any dim works. ids are
    // int32 token ids (non-negative, read as u32). A pure copy, so the result is
    // bitwise exact against the managed gather.
    //
    // Params (storage order, offsets):
    //   [0]  u64 table   embedding table (vocab*dim floats)
    //   [8]  u64 ids     int32 token ids (outRows entries)
    //   [16] u64 y       gathered rows (outRows*dim floats)
    //   [24] u32 dim     embedding dimension
    // -----------------------------------------------------------------------
    public const string EmbeddingGather = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry embedding_gather(
    .param .u64 paramTable,
    .param .u64 paramIds,
    .param .u64 paramY,
    .param .u32 paramDim)
{
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .f32 %f<4>;
    .reg .u64 %rd<8>;

    mov.u32 %r1, %ctaid.x;             // r1 = output row i
    mov.u32 %r2, %tid.x;               // r2 = d (starts at tid)
    ld.param.u32 %r3, [paramDim];      // r3 = dim

    // id = ids[i]  (int32, non-negative token id)
    ld.param.u64 %rd1, [paramIds];
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd2, %rd1, %rd2;
    ld.global.u32 %r5, [%rd2];         // r5 = id

    // tableRowBase = id * dim ; outRowBase = i * dim
    mul.lo.u32 %r6, %r5, %r3;
    mul.lo.u32 %r7, %r1, %r3;

    ld.param.u64 %rd3, [paramTable];
    ld.param.u64 %rd4, [paramY];

    // d = tid; loop while d < dim
    setp.ge.u32 %p1, %r2, %r3;
    @%p1 bra EXIT;
EMB_LOOP:
    // val = table[id*dim + d]
    add.u32 %r8, %r6, %r2;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd5, %rd3, %rd5;
    ld.global.f32 %f1, [%rd5];
    // y[i*dim + d] = val
    add.u32 %r10, %r7, %r2;
    mul.wide.u32 %rd6, %r10, 4;
    add.u64 %rd6, %rd4, %rd6;
    st.global.f32 [%rd6], %f1;
    // d += 256
    add.u32 %r2, %r2, 256;
    setp.lt.u32 %p2, %r2, %r3;
    @%p2 bra EMB_LOOP;
EXIT:
    ret;
}
""";

    // -----------------------------------------------------------------------
    // rope_apply (Chunk L): rotary position embedding, split-half rotation
    // (RopeOps.Apply). The cos/sin tables are built CPU-side (RopeOps.BuildTables,
    // torch-validated) and uploaded; this kernel only applies the rotation:
    //   half = headDim/2
    //   rot  = d < half ? -x[t, d+half] : x[t, d-half]
    //   y[t,d] = x[t,d]*cos[t,d] + rot*sin[t,d]
    // One block per row (grid = rows); threads stride the head_dim. fma keeps the
    // rotation within 1e-2 of the managed mul+add form.
    //
    // Params (storage order, offsets):
    //   [0]  u64 x        input  (rows*headDim floats)
    //   [8]  u64 cos      cos table (rows*headDim floats, halves duplicated)
    //   [16] u64 sin      sin table (rows*headDim floats)
    //   [24] u64 y        output (rows*headDim floats)
    //   [32] u32 headDim  even
    // -----------------------------------------------------------------------
    public const string RopeApply = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry rope_apply(
    .param .u64 paramX,
    .param .u64 paramCos,
    .param .u64 paramSin,
    .param .u64 paramY,
    .param .u32 paramHeadDim)
{
    .reg .pred %p<4>;
    .reg .u32 %r<20>;
    .reg .f32 %f<12>;
    .reg .u64 %rd<8>;

    mov.u32 %r1, %ctaid.x;             // r1 = row t
    mov.u32 %r2, %tid.x;               // r2 = d (starts at tid)
    ld.param.u32 %r3, [paramHeadDim];  // r3 = headDim
    shr.u32 %r4, %r3, 1;               // r4 = half

    // base = t * headDim
    mul.lo.u32 %r5, %r1, %r3;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramCos];
    ld.param.u64 %rd3, [paramSin];
    ld.param.u64 %rd4, [paramY];

    // d = tid; loop while d < headDim
    setp.ge.u32 %p1, %r2, %r3;
    @%p1 bra EXIT;
ROPE_LOOP:
    // pos = base + d ; byteoff = pos*4
    add.u32 %r6, %r5, %r2;
    mul.wide.u32 %rd6, %r6, 4;
    // x = x[base+d]
    add.u64 %rd5, %rd1, %rd6;
    ld.global.f32 %f1, [%rd5];
    // cos = cos[base+d]
    add.u64 %rd5, %rd2, %rd6;
    ld.global.f32 %f2, [%rd5];
    // sin = sin[base+d]
    add.u64 %rd5, %rd3, %rd6;
    ld.global.f32 %f3, [%rd5];

    // partnerD = d < half ? d+half : d-half
    setp.lt.u32 %p2, %r2, %r4;
    add.u32 %r8, %r2, %r4;             // d+half
    sub.u32 %r9, %r2, %r4;             // d-half
    mov.u32 %r10, %r9;                 // default: d-half
    @%p2 mov.u32 %r10, %r8;            // d<half: d+half

    // rot_raw = x[base + partnerD]
    add.u32 %r11, %r5, %r10;
    mul.wide.u32 %rd7, %r11, 4;
    add.u64 %rd5, %rd1, %rd7;
    ld.global.f32 %f4, [%rd5];

    // rot = d<half ? -rot_raw : rot_raw
    neg.f32 %f5, %f4;
    mov.f32 %f6, %f4;                  // default: rot_raw
    @%p2 mov.f32 %f6, %f5;             // d<half: -rot_raw

    // y = x*cos + rot*sin
    mul.f32 %f7, %f1, %f2;
    fma.rn.f32 %f8, %f6, %f3, %f7;

    // y[base+d] = y
    add.u64 %rd5, %rd4, %rd6;
    st.global.f32 [%rd5], %f8;

    // d += 256
    add.u32 %r2, %r2, 256;
    setp.lt.u32 %p3, %r2, %r3;
    @%p3 bra ROPE_LOOP;
EXIT:
    ret;
}
""";

    /// <summary>
    /// qkv_prep_f32 — fused attention prep (chunk AB-1): the per-head QKV gather +
    /// q/k RMSNorm + rope sequence (7 launches per head — the decode ladder's
    /// launch-count driver) in ONE launch. One thread per (row, head) item
    /// (items = t*nh): gathers the q/k/v rows from the fused (t, 3g) [q|k|v]
    /// buffer, applies the shipped rmsnorm_f32 math (y = x/sqrt(mean(x^2)+eps)*w)
    /// and rope_apply split-half rotation (y[d] = x[d]*cos[d] + rot*sin[d], rot =
    /// d&lt;half ? -x[d+half] : x[d-half]) to q and k, and copies v through. Outputs
    /// are head-major (nh, t, hd) so the per-head scores/pv GEMMs keep reading
    /// contiguous (t, hd) operands. Parameters: 8 pointers (qkv, qnW, knW, cos,
    /// sin, qOut, kOut, vOut — u64), then t, g, hd, nh (u32), then eps (f32).
    /// Launched 1-D with ceil(t*nh/256) blocks.
    /// </summary>
    public const string QkvPrepF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry qkv_prep_f32(
    .param .u64 paramQkv,
    .param .u64 paramQnW,
    .param .u64 paramKnW,
    .param .u64 paramCos,
    .param .u64 paramSin,
    .param .u64 paramQOut,
    .param .u64 paramKOut,
    .param .u64 paramVOut,
    .param .u32 paramT,
    .param .u32 paramG,
    .param .u32 paramHd,
    .param .u32 paramNh,
    .param .f32 paramEps)
{
    .reg .pred %p<8>;
    .reg .u32  %r<32>;
    .reg .f32  %f<28>;
    .reg .u64  %rd<20>;

    ld.param.u64 %rd1, [paramQkv];
    ld.param.u64 %rd2, [paramQnW];
    ld.param.u64 %rd3, [paramKnW];
    ld.param.u64 %rd4, [paramCos];
    ld.param.u64 %rd5, [paramSin];
    ld.param.u64 %rd6, [paramQOut];
    ld.param.u64 %rd7, [paramKOut];
    ld.param.u64 %rd8, [paramVOut];
    ld.param.u32 %r1, [paramT];
    ld.param.u32 %r2, [paramG];
    ld.param.u32 %r3, [paramHd];
    ld.param.u32 %r4, [paramNh];
    ld.param.f32 %f1, [paramEps];

    // ---- one thread per (row, head) item ----
    mov.u32 %r9, %ctaid.x;
    shl.b32 %r9, %r9, 8;
    mov.u32 %r10, %tid.x;
    add.u32 %r10, %r10, %r9;        // item
    mul.lo.u32 %r11, %r1, %r4;      // items = t * nh
    setp.ge.u32 %p1, %r10, %r11;
    @%p1 bra EXIT;

    div.u32 %r12, %r10, %r4;        // row
    mul.lo.u32 %r13, %r12, %r4;
    sub.u32 %r14, %r10, %r13;       // head

    // qBase = row*3g + head*hd; kBase = qBase + g; vBase = qBase + 2g
    add.u32 %r15, %r2, %r2;         // 2g
    add.u32 %r15, %r15, %r2;        // 3g
    mul.lo.u32 %r16, %r12, %r15;    // row*3g
    mul.lo.u32 %r17, %r14, %r3;     // head*hd
    add.u32 %r18, %r16, %r17;       // qBase
    add.u32 %r19, %r18, %r2;        // kBase
    add.u32 %r20, %r19, %r2;        // vBase

    // outBase = (head*t + row)*hd (head-major outputs)
    mul.lo.u32 %r21, %r14, %r1;
    add.u32 %r21, %r21, %r12;
    mul.lo.u32 %r21, %r21, %r3;

    // rope table row base = row*hd; half = hd/2; half in bytes
    mul.lo.u32 %r22, %r12, %r3;
    shr.u32 %r23, %r3, 1;
    mul.wide.u32 %rd15, %r23, 4;    // halfByte

    // ================= Q: sum of squares =================
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd9, %rd1, %rd9;       // qAddr walk
    mov.f32 %f2, 0f00000000;        // acc
    mov.u32 %r24, 0;                // d
Q_SQ:
    ld.global.f32 %f3, [%rd9];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u64 %rd9, %rd9, 4;
    add.u32 %r24, %r24, 1;
    setp.lt.u32 %p2, %r24, %r3;
    @%p2 bra Q_SQ;

    // inv = 1 / sqrt(acc/hd + eps)  (same math as rmsnorm_f32)
    cvt.rn.f32.u32 %f4, %r3;
    div.rn.f32 %f5, %f2, %f4;
    add.f32 %f5, %f5, %f1;
    sqrt.rn.f32 %f5, %f5;
    mov.f32 %f6, 0f3F800000;
    div.rn.f32 %f6, %f6, %f5;       // inv

    // ================= Q: rope pairs (p = 0..half-1) =================
    mul.wide.u32 %rd16, %r22, 4;    // rope row byte offset
    mul.wide.u32 %rd17, %r21, 4;    // out base byte offset
    mov.u32 %r25, 0;                // p
Q_ROPE:
    mul.wide.u32 %rd9, %r25, 4;     // p in bytes
    // q1 = qkv[qBase+p], q2 = qkv[qBase+p+half]
    add.u32 %r26, %r18, %r25;
    add.u32 %r27, %r26, %r23;
    mul.wide.u32 %rd10, %r26, 4;
    mul.wide.u32 %rd11, %r27, 4;
    add.u64 %rd12, %rd1, %rd10;
    add.u64 %rd13, %rd1, %rd11;
    ld.global.f32 %f7, [%rd12];     // q1 raw
    ld.global.f32 %f8, [%rd13];     // q2 raw
    // w1 = qnW[p], w2 = qnW[p+half]
    add.u64 %rd12, %rd2, %rd9;
    add.u64 %rd13, %rd12, %rd15;
    ld.global.f32 %f9, [%rd12];
    ld.global.f32 %f10, [%rd13];
    // n1 = q1*inv*w1, n2 = q2*inv*w2
    mul.f32 %f11, %f7, %f6;
    mul.f32 %f11, %f11, %f9;
    mul.f32 %f12, %f8, %f6;
    mul.f32 %f12, %f12, %f10;
    // c1/c2 = cos[ropeBase+p / +half], s1/s2 = sin[...]
    add.u64 %rd12, %rd4, %rd16;
    add.u64 %rd13, %rd12, %rd9;
    add.u64 %rd14, %rd13, %rd15;
    ld.global.f32 %f13, [%rd13];    // c1
    ld.global.f32 %f14, [%rd14];    // c2
    add.u64 %rd12, %rd5, %rd16;
    add.u64 %rd13, %rd12, %rd9;
    add.u64 %rd14, %rd13, %rd15;
    ld.global.f32 %f15, [%rd13];    // s1
    ld.global.f32 %f16, [%rd14];    // s2
    // y1 = n1*c1 - n2*s1 ; y2 = n2*c2 + n1*s2  (rope_apply split-half)
    mul.f32 %f17, %f11, %f13;
    mul.f32 %f18, %f12, %f15;
    sub.f32 %f17, %f17, %f18;
    mul.f32 %f18, %f12, %f14;
    fma.rn.f32 %f19, %f11, %f16, %f18;
    // store qOut[outBase+p], qOut[outBase+p+half]
    add.u64 %rd12, %rd6, %rd17;
    add.u64 %rd13, %rd12, %rd9;
    add.u64 %rd14, %rd13, %rd15;
    st.global.f32 [%rd13], %f17;
    st.global.f32 [%rd14], %f19;

    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p3, %r25, %r23;
    @%p3 bra Q_ROPE;

    // ================= K: sum of squares =================
    mul.wide.u32 %rd9, %r19, 4;
    add.u64 %rd9, %rd1, %rd9;       // kAddr walk
    mov.f32 %f2, 0f00000000;
    mov.u32 %r24, 0;
K_SQ:
    ld.global.f32 %f3, [%rd9];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u64 %rd9, %rd9, 4;
    add.u32 %r24, %r24, 1;
    setp.lt.u32 %p2, %r24, %r3;
    @%p2 bra K_SQ;

    cvt.rn.f32.u32 %f4, %r3;
    div.rn.f32 %f5, %f2, %f4;
    add.f32 %f5, %f5, %f1;
    sqrt.rn.f32 %f5, %f5;
    mov.f32 %f6, 0f3F800000;
    div.rn.f32 %f6, %f6, %f5;       // inv_k (f6 reset to 1.0 — it held inv_q)

    // ================= K: rope pairs =================
    mov.u32 %r25, 0;
K_ROPE:
    mul.wide.u32 %rd9, %r25, 4;
    add.u32 %r26, %r19, %r25;
    add.u32 %r27, %r26, %r23;
    mul.wide.u32 %rd10, %r26, 4;
    mul.wide.u32 %rd11, %r27, 4;
    add.u64 %rd12, %rd1, %rd10;
    add.u64 %rd13, %rd1, %rd11;
    ld.global.f32 %f7, [%rd12];
    ld.global.f32 %f8, [%rd13];
    add.u64 %rd12, %rd3, %rd9;      // knW
    add.u64 %rd13, %rd12, %rd15;
    ld.global.f32 %f9, [%rd12];
    ld.global.f32 %f10, [%rd13];
    mul.f32 %f11, %f7, %f6;
    mul.f32 %f11, %f11, %f9;
    mul.f32 %f12, %f8, %f6;
    mul.f32 %f12, %f12, %f10;
    add.u64 %rd12, %rd4, %rd16;
    add.u64 %rd13, %rd12, %rd9;
    add.u64 %rd14, %rd13, %rd15;
    ld.global.f32 %f13, [%rd13];
    ld.global.f32 %f14, [%rd14];
    add.u64 %rd12, %rd5, %rd16;
    add.u64 %rd13, %rd12, %rd9;
    add.u64 %rd14, %rd13, %rd15;
    ld.global.f32 %f15, [%rd13];
    ld.global.f32 %f16, [%rd14];
    mul.f32 %f17, %f11, %f13;
    mul.f32 %f18, %f12, %f15;
    sub.f32 %f17, %f17, %f18;
    mul.f32 %f18, %f12, %f14;
    fma.rn.f32 %f19, %f11, %f16, %f18;
    add.u64 %rd12, %rd7, %rd17;
    add.u64 %rd13, %rd12, %rd9;
    add.u64 %rd14, %rd13, %rd15;
    st.global.f32 [%rd13], %f17;
    st.global.f32 [%rd14], %f19;

    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p3, %r25, %r23;
    @%p3 bra K_ROPE;

    // ================= V: plain gather copy =================
    mul.wide.u32 %rd9, %r20, 4;
    add.u64 %rd10, %rd1, %rd9;      // vAddr walk
    mul.wide.u32 %rd9, %r21, 4;
    add.u64 %rd11, %rd8, %rd9;      // vOut walk
    mov.u32 %r24, 0;
V_COPY:
    ld.global.f32 %f3, [%rd10];
    st.global.f32 [%rd11], %f3;
    add.u64 %rd10, %rd10, 4;
    add.u64 %rd11, %rd11, 4;
    add.u32 %r24, %r24, 1;
    setp.lt.u32 %p2, %r24, %r3;
    @%p2 bra V_COPY;

EXIT:
    ret;
}
""";

    /// <summary>
    /// sgemm_f32_tn_batched — the chunk-AA tiled transposed-B GEMM with a grid-z
    /// batch index (chunk AB-2): `batch` independent C[M,N] = A[M,K] · B[N,K]^T
    /// problems packed contiguously (A [batch,M,K], B [batch,N,K], C [batch,M,N],
    /// row-major fp32) — the head-major attention layout the fused prep produces.
    /// Strides are derived in-kernel from M/N/K, so the parameter layout is
    /// identical to the single TN GEMM. Launched with grid
    /// (ceil(N/32), ceil(M/32), batch) and 256 threads.
    /// </summary>
    public const string SgemmF32TnBatched = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry sgemm_f32_tn_batched(
    .param .u64 paramA,
    .param .u64 paramB,
    .param .u64 paramC,
    .param .u32 paramM,
    .param .u32 paramK,
    .param .u32 paramN)
{
    .shared .align 4 .f32 tileA[512]; // [32][16]: A rows x K-step
    .shared .align 4 .f32 tileB[512]; // [16][32]: K-step x B rows (= C cols)

    .reg .pred  %p<6>;
    .reg .u32   %r<34>;
    .reg .f32   %f<14>;
    .reg .u64   %rd<10>;

    ld.param.u64 %rd1, [paramA];
    ld.param.u64 %rd2, [paramB];
    ld.param.u64 %rd3, [paramC];
    ld.param.u32 %r1, [paramM];
    ld.param.u32 %r2, [paramK];
    ld.param.u32 %r3, [paramN];

    // Strided-batch offsets: A [batch,M,K], B [batch,N,K], C [batch,M,N]
    // contiguous; strides derived from M/N/K, batch index from %ctaid.z.
    mov.u32 %r31, %ctaid.z;
    mul.lo.u32 %r32, %r1, %r2;       // strideA = M*K
    mul.lo.u32 %r32, %r32, 4;        // ... in bytes
    mul.wide.u32 %rd4, %r31, %r32;   // z * strideA (u64)
    add.u64 %rd1, %rd1, %rd4;
    mul.lo.u32 %r32, %r3, %r2;       // strideB = N*K (TN: b is [n, k])
    mul.lo.u32 %r32, %r32, 4;
    mul.wide.u32 %rd4, %r31, %r32;
    add.u64 %rd2, %rd2, %rd4;
    mul.lo.u32 %r32, %r1, %r3;       // strideC = M*N
    mul.lo.u32 %r32, %r32, 4;
    mul.wide.u32 %rd4, %r31, %r32;
    add.u64 %rd3, %rd3, %rd4;

    mov.u32 %r4, %tid.x;       // 0..255 (1D block, 16x16)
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

    // B[col0, t+ty] -> tileB[ty][tx] — TN layout: b is [n, k] row-major, so the
    // address is col0*k + (t+ty); reads are strided by k and the shared tile
    // absorbs the transpose (zero-filled out of bounds)
    add.u32 %r24, %r18, %r5;    // b_k = t + ty
    setp.lt.u32 %p4, %r24, %r2;
    setp.lt.u32 %p2, %r8, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f7, 0f00000000;
    @!%p2 bra S_B0;
    mad.lo.u32 %r20, %r8, %r2, %r24;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f7, [%rd5];
S_B0:
    add.u32 %r23, %r22, %r16;
    st.shared.f32 [%r23], %f7;

    // B[col1, t+ty] -> tileB[ty][tx+16]
    setp.lt.u32 %p2, %r9, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f8, 0f00000000;
    @!%p2 bra S_B1;
    mad.lo.u32 %r20, %r9, %r2, %r24;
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
    /// head_scatter_all_f32 — fused head scatter (chunk AB-2): copies the
    /// head-major pv output (nh, t, hd) into the interleaved (t, nh*hd)
    /// attention buffer — out[r, h*hd + d] = in[h, r, d] — in ONE launch
    /// (the per-head scatter was 8 launches per layer). One thread per
    /// (row, head) item (items = t*nh), serial hd copy. Parameters: in, out
    /// (u64), then t, g, hd, nh (u32). Launched 1-D with ceil(t*nh/256) blocks.
    /// </summary>
    public const string HeadScatterAllF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry head_scatter_all_f32(
    .param .u64 paramIn,
    .param .u64 paramOut,
    .param .u32 paramT,
    .param .u32 paramG,
    .param .u32 paramHd,
    .param .u32 paramNh)
{
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<6>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd1, [paramIn];
    ld.param.u64 %rd2, [paramOut];
    ld.param.u32 %r1, [paramT];
    ld.param.u32 %r2, [paramG];
    ld.param.u32 %r3, [paramHd];
    ld.param.u32 %r4, [paramNh];

    // ---- one thread per (row, head) item ----
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r5, %r5, 8;
    mov.u32 %r6, %tid.x;
    add.u32 %r6, %r6, %r5;        // item
    mul.lo.u32 %r7, %r1, %r4;     // items = t * nh
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra EXIT;

    div.u32 %r8, %r6, %r4;        // row
    mul.lo.u32 %r9, %r8, %r4;
    sub.u32 %r10, %r6, %r9;       // head

    // inBase = (head*t + row)*hd ; outBase = row*g + head*hd
    mul.lo.u32 %r11, %r10, %r1;
    add.u32 %r11, %r11, %r8;
    mul.lo.u32 %r11, %r11, %r3;   // inBase
    mul.lo.u32 %r12, %r8, %r2;
    mad.lo.u32 %r12, %r10, %r3, %r12;  // outBase

    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd3, %rd1, %rd3;     // inAddr walk
    mul.wide.u32 %rd4, %r12, 4;
    add.u64 %rd4, %rd2, %rd4;     // outAddr walk
    mov.u32 %r13, 0;              // d
COPY:
    ld.global.f32 %f1, [%rd3];
    st.global.f32 [%rd4], %f1;
    add.u64 %rd3, %rd3, 4;
    add.u64 %rd4, %rd4, 4;
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p2, %r13, %r3;
    @%p2 bra COPY;

EXIT:
    ret;
}
""";

    /// <summary>
    /// matmul_transposed_b_f32_tiled_w4 — the chunk-AA tiled transposed-B GEMM
    /// with WIDER register tiling (chunk AC-2): the same 32x32 block tile,
    /// grid, and parameter contract, but 64 threads (8x8) each computing a
    /// 4x4 register sub-tile — 8 shared loads + 16 FMAs per k instead of the
    /// single kernel's 4 + 4, doubling the FMA-per-load ratio. AC-1 falsified
    /// the global-latency hypothesis (double buffering measured 1.01x),
    /// proving the fp32 bottleneck is the instruction mix; this kernel
    /// attacks exactly that. tileA is padded to stride 17 so the four
    /// distinct-row A reads per warp hit four distinct banks (stride 16
    /// collides once reads stop being broadcasts); tileB keeps stride 32 (B
    /// reads are tx broadcasts — conflict-free). Output is bitwise identical
    /// to the single kernel (one FMA per output element per k, ascending,
    /// over the same zero-filled shared values). Launched with grid
    /// (ceil(N/32), ceil(M/32)) and 64 threads. Parameters: pointers a, b, c
    /// (u64), then m, k, n (u32) — the same byte layout as GpuGemmOps.
    /// </summary>
    public const string MatMulTransposedBF32TiledW4 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry matmul_transposed_b_f32_tiled_w4(
    .param .u64 paramA,
    .param .u64 paramB,
    .param .u64 paramC,
    .param .u32 paramM,
    .param .u32 paramK,
    .param .u32 paramN)
{
    // Chunk AC-2: the chunk-AA 32x32 tiled TN GEMM with WIDER register
    // tiling — 64 threads (8x8) each computing a 4x4 register sub-tile, so
    // the inner loop does 8 shared loads + 16 FMAs per k (2 FMA per load)
    // instead of the single kernel's 4 loads + 4 FMAs (1 per load). AC-1
    // falsified the latency hypothesis (double buffering = 1.01x), locating
    // the fp32 bottleneck in the instruction mix; this kernel attacks it.
    // tileA is padded to stride 17: the four distinct-row A reads per warp
    // then hit four distinct banks (stride 16 maps every row to banks
    // {k, 16+k} — a 4-way conflict once reads stop being broadcasts);
    // tileB keeps stride 32 (B reads are tx broadcasts — conflict-free).
    // Same parameter contract, grid, and math as the single kernel: every
    // output element accumulates exactly one FMA per k in ascending order
    // over the same (zero-filled) shared values, so results are bitwise
    // identical to the single kernel. Launched with grid
    // (ceil(N/32), ceil(M/32)) and 64 threads.
    .shared .align 4 .f32 tileA[544]; // [32][17]: A rows x K-step, padded
    .shared .align 4 .f32 tileB[512]; // [16][32]: K-step x B rows (= C cols)

    .reg .pred  %p<6>;
    .reg .u32   %r<40>;
    .reg .f32   %f<28>;
    .reg .u64   %rd<6>;

    ld.param.u64 %rd1, [paramA];
    ld.param.u64 %rd2, [paramB];
    ld.param.u64 %rd3, [paramC];
    ld.param.u32 %r1, [paramM];
    ld.param.u32 %r2, [paramK];
    ld.param.u32 %r3, [paramN];

    mov.u32 %r4, %tid.x;        // 0..63 (1D block, 8x8)
    shr.u32 %r5, %r4, 3;        // ty = 0..7
    and.b32 %r4, %r4, 7;        // tx = 0..7
    mov.u32 %r6, %ctaid.x;      // bx: N tile
    mov.u32 %r7, %ctaid.y;      // by: M tile

    shl.b32 %r9, %r7, 5;
    shl.b32 %r20, %r5, 2;
    add.u32 %r9, %r9, %r20;     // rowBase = by*32 + ty*4 (global row)
    shl.b32 %r10, %r6, 5;
    shl.b32 %r20, %r4, 2;
    add.u32 %r10, %r10, %r20;   // colBase = bx*32 + tx*4 (global col)
    shl.b32 %r11, %r4, 1;       // tx*2 (A tile-local col base)
    shl.b32 %r12, %r5, 1;       // ty*2 (B tile-local krow base)

    // tileA store base = tileA + ty*272 + tx*8 (tile-local; 17 floats = 68 B per row)
    mov.u32 %r13, tileA;
    shl.b32 %r20, %r5, 8;
    shl.b32 %r21, %r5, 4;
    add.u32 %r20, %r20, %r21;   // ty*272
    shl.b32 %r21, %r4, 3;       // + tx*8
    add.u32 %r20, %r20, %r21;   // ty*272 + tx*8
    add.u32 %r13, %r13, %r20;

    // tileB store base = tileB + ty*256 + tx*16 (tile-local; 32 floats = 128 B per krow)
    mov.u32 %r15, tileB;
    shl.b32 %r20, %r5, 8;
    shl.b32 %r21, %r4, 4;
    add.u32 %r20, %r20, %r21;
    add.u32 %r15, %r15, %r20;

    // Inner-loop bases: aBase_i = tileA + (ty*4+i)*68; bBase_j = tileB + (tx*4+j)*4
    mov.u32 %r20, tileA;
    mad.lo.u32 %r25, %r5, 272, %r20;
    add.u32 %r26, %r25, 68;
    add.u32 %r27, %r25, 136;
    add.u32 %r28, %r25, 204;
    mov.u32 %r20, tileB;
    mad.lo.u32 %r29, %r4, 16, %r20;
    add.u32 %r30, %r29, 4;
    add.u32 %r31, %r29, 8;
    add.u32 %r32, %r29, 12;

    mov.f32 %f1, 0f00000000;    // acc[0][0]
    mov.f32 %f2, 0f00000000;    // acc[0][1]
    mov.f32 %f3, 0f00000000;    // acc[0][2]
    mov.f32 %f4, 0f00000000;    // acc[0][3]
    mov.f32 %f5, 0f00000000;    // acc[1][0]
    mov.f32 %f6, 0f00000000;    // acc[1][1]
    mov.f32 %f7, 0f00000000;    // acc[1][2]
    mov.f32 %f8, 0f00000000;    // acc[1][3]
    mov.f32 %f9, 0f00000000;    // acc[2][0]
    mov.f32 %f10, 0f00000000;    // acc[2][1]
    mov.f32 %f11, 0f00000000;    // acc[2][2]
    mov.f32 %f12, 0f00000000;    // acc[2][3]
    mov.f32 %f13, 0f00000000;    // acc[3][0]
    mov.f32 %f14, 0f00000000;    // acc[3][1]
    mov.f32 %f15, 0f00000000;    // acc[3][2]
    mov.f32 %f16, 0f00000000;    // acc[3][3]

    mov.u32 %r16, 0;            // t: K-tile cursor
T_LOOP:
    setp.ge.u32 %p1, %r16, %r2;
    @%p1 bra T_DONE;

    add.u32 %r17, %r16, %r12;   // B krow base = t + ty*2
    add.u32 %r18, %r16, %r11;   // A col base = t + tx*2

    // ---- A tile: rows rowBase+{0..3}, cols t+tx*2+{0..1} (zero-filled OOB) ----
    add.u32 %r20, %r9, 0;
    add.u32 %r21, %r18, 0;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LA00;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f25, [%rd5];
LA00:
    add.u32 %r23, %r13, 0;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r9, 0;
    add.u32 %r21, %r18, 1;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LA01;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f25, [%rd5];
LA01:
    add.u32 %r23, %r13, 4;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r9, 1;
    add.u32 %r21, %r18, 0;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LA10;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f25, [%rd5];
LA10:
    add.u32 %r23, %r13, 68;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r9, 1;
    add.u32 %r21, %r18, 1;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LA11;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f25, [%rd5];
LA11:
    add.u32 %r23, %r13, 72;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r9, 2;
    add.u32 %r21, %r18, 0;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LA20;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f25, [%rd5];
LA20:
    add.u32 %r23, %r13, 136;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r9, 2;
    add.u32 %r21, %r18, 1;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LA21;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f25, [%rd5];
LA21:
    add.u32 %r23, %r13, 140;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r9, 3;
    add.u32 %r21, %r18, 0;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LA30;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f25, [%rd5];
LA30:
    add.u32 %r23, %r13, 204;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r9, 3;
    add.u32 %r21, %r18, 1;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LA31;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f25, [%rd5];
LA31:
    add.u32 %r23, %r13, 208;
    st.shared.f32 [%r23], %f25;

    // ---- B tile: cols colBase+{0..3}, krows t+ty*2+{0..1} (zero-filled OOB;
    //      TN layout: b is [n, k] row-major, address col*K + krow) ----
    add.u32 %r20, %r10, 0;
    add.u32 %r21, %r17, 0;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LB00;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f25, [%rd5];
LB00:
    add.u32 %r23, %r15, 0;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r10, 0;
    add.u32 %r21, %r17, 1;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LB01;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f25, [%rd5];
LB01:
    add.u32 %r23, %r15, 128;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r10, 1;
    add.u32 %r21, %r17, 0;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LB10;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f25, [%rd5];
LB10:
    add.u32 %r23, %r15, 4;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r10, 1;
    add.u32 %r21, %r17, 1;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LB11;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f25, [%rd5];
LB11:
    add.u32 %r23, %r15, 132;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r10, 2;
    add.u32 %r21, %r17, 0;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LB20;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f25, [%rd5];
LB20:
    add.u32 %r23, %r15, 8;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r10, 2;
    add.u32 %r21, %r17, 1;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LB21;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f25, [%rd5];
LB21:
    add.u32 %r23, %r15, 136;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r10, 3;
    add.u32 %r21, %r17, 0;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LB30;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f25, [%rd5];
LB30:
    add.u32 %r23, %r15, 12;
    st.shared.f32 [%r23], %f25;

    add.u32 %r20, %r10, 3;
    add.u32 %r21, %r17, 1;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f25, 0f00000000;
    @!%p2 bra LB31;
    mad.lo.u32 %r22, %r20, %r2, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f25, [%rd5];
LB31:
    add.u32 %r23, %r15, 140;
    st.shared.f32 [%r23], %f25;

    bar.sync 0;

    // ---- Inner K loop: k = 0..15 (zero-padded tail costs nothing) ----
    mov.u32 %r33, 0;            // k*4
    mov.u32 %r34, 0;            // k*128
    mov.u32 %r35, 0;            // k cursor
K_LOOP:
    add.u32 %r37, %r25, %r33;
    ld.shared.f32 %f17, [%r37];
    add.u32 %r37, %r26, %r33;
    ld.shared.f32 %f18, [%r37];
    add.u32 %r37, %r27, %r33;
    ld.shared.f32 %f19, [%r37];
    add.u32 %r37, %r28, %r33;
    ld.shared.f32 %f20, [%r37];
    add.u32 %r37, %r29, %r34;
    ld.shared.f32 %f21, [%r37];
    add.u32 %r37, %r30, %r34;
    ld.shared.f32 %f22, [%r37];
    add.u32 %r37, %r31, %r34;
    ld.shared.f32 %f23, [%r37];
    add.u32 %r37, %r32, %r34;
    ld.shared.f32 %f24, [%r37];

    fma.rn.f32 %f1, %f17, %f21, %f1;
    fma.rn.f32 %f2, %f17, %f22, %f2;
    fma.rn.f32 %f3, %f17, %f23, %f3;
    fma.rn.f32 %f4, %f17, %f24, %f4;
    fma.rn.f32 %f5, %f18, %f21, %f5;
    fma.rn.f32 %f6, %f18, %f22, %f6;
    fma.rn.f32 %f7, %f18, %f23, %f7;
    fma.rn.f32 %f8, %f18, %f24, %f8;
    fma.rn.f32 %f9, %f19, %f21, %f9;
    fma.rn.f32 %f10, %f19, %f22, %f10;
    fma.rn.f32 %f11, %f19, %f23, %f11;
    fma.rn.f32 %f12, %f19, %f24, %f12;
    fma.rn.f32 %f13, %f20, %f21, %f13;
    fma.rn.f32 %f14, %f20, %f22, %f14;
    fma.rn.f32 %f15, %f20, %f23, %f15;
    fma.rn.f32 %f16, %f20, %f24, %f16;

    add.u32 %r33, %r33, 4;
    add.u32 %r34, %r34, 128;
    add.u32 %r35, %r35, 1;
    setp.ge.u32 %p1, %r35, 16;
    @!%p1 bra K_LOOP;

    bar.sync 0;
    add.u32 %r16, %r16, 16;
    bra T_LOOP;
T_DONE:
    // ---- Epilogue: 16 predicated stores (row < M && col < N) ----
    add.u32 %r20, %r9, 0;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 0;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f1;
    add.u32 %r20, %r9, 0;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 1;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f2;
    add.u32 %r20, %r9, 0;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 2;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f3;
    add.u32 %r20, %r9, 0;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 3;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f4;
    add.u32 %r20, %r9, 1;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 0;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f5;
    add.u32 %r20, %r9, 1;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 1;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f6;
    add.u32 %r20, %r9, 1;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 2;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f7;
    add.u32 %r20, %r9, 1;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 3;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f8;
    add.u32 %r20, %r9, 2;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 0;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f9;
    add.u32 %r20, %r9, 2;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 1;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f10;
    add.u32 %r20, %r9, 2;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 2;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f11;
    add.u32 %r20, %r9, 2;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 3;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f12;
    add.u32 %r20, %r9, 3;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 0;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f13;
    add.u32 %r20, %r9, 3;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 1;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f14;
    add.u32 %r20, %r9, 3;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 2;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f15;
    add.u32 %r20, %r9, 3;
    setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r21, %r10, 3;
    setp.lt.u32 %p2, %r21, %r3;
    and.pred %p3, %p1, %p2;
    mad.lo.u32 %r22, %r20, %r3, %r21;
    mul.wide.u32 %rd4, %r22, 4;
    add.u64 %rd5, %rd3, %rd4;
    @%p3 st.global.f32 [%rd5], %f16;
EXIT:
    ret;
}
""";

    /// <summary>
    /// matmul_transposed_b_f32_tiled_db — the chunk-AA tiled transposed-B GEMM,
    /// DOUBLE-BUFFERED (chunk AC-1): two shared-tile pairs (4 × [512] fp32 =
    /// 8 KB), K step 16, ONE barrier per K tile — the global loads of tile
    /// kt+16 overlap the compute of tile kt, hiding global-memory latency
    /// behind FMAs. The compute reads the same shared values in the same order
    /// as the single-buffered kernel, so the fp32 output is bitwise identical
    /// (the test asserts exactly that). Same parameter contract as the single
    /// kernel; launched with grid (ceil(N/32), ceil(M/32)) × 256 threads.
    /// </summary>
    public const string MatMulTransposedBF32TiledDb = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry matmul_transposed_b_f32_tiled_db(
    .param .u64 paramA,
    .param .u64 paramB,
    .param .u64 paramC,
    .param .u32 paramM,
    .param .u32 paramK,
    .param .u32 paramN)
{
    // Double-buffered shared tiles: two [32][16] A tiles + two [16][32] B
    // tiles (2048 B each); pair 1 at tileA1/tileB1.
    .shared .align 4 .f32 tileA0[512]; // [32][16]: A rows x K-step
    .shared .align 4 .f32 tileB0[512]; // [16][32]: K-step x B rows (= C cols)
    .shared .align 4 .f32 tileA1[512];
    .shared .align 4 .f32 tileB1[512];

    .reg .pred  %p<7>;
    .reg .u32   %r<40>;
    .reg .f32   %f<14>;
    .reg .u64   %rd<8>;

    ld.param.u64 %rd1, [paramA];
    ld.param.u64 %rd2, [paramB];
    ld.param.u64 %rd3, [paramC];
    ld.param.u32 %r1, [paramM];
    ld.param.u32 %r2, [paramK];
    ld.param.u32 %r3, [paramN];

    mov.u32 %r4, %tid.x;       // 0..255 (1D block, 16x16)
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

    // Precomputed shared-store offsets (identical to the single kernel)
    shl.b32 %r12, %r5, 4;
    add.u32 %r12, %r12, %r4;
    shl.b32 %r13, %r12, 2;      // offA0 = (ty*16 + tx)*4
    add.u32 %r14, %r13, 1024;   // offA1 = offA0 + 256*4 (row + 16)

    shl.b32 %r15, %r5, 5;
    add.u32 %r15, %r15, %r4;
    shl.b32 %r16, %r15, 2;      // offB0 = (ty*32 + tx)*4
    add.u32 %r17, %r16, 64;     // offB1 = offB0 + 16*4 (col + 16)

    // Buffer-pair base addresses + the current pair (starts at pair 0)
    mov.u32 %r32, tileA0;
    mov.u32 %r33, tileA1;
    mov.u32 %r34, tileB0;
    mov.u32 %r35, tileB1;
    mov.u32 %r21, %r32;         // sA = current A base
    mov.u32 %r22, %r34;         // sB = current B base

    mov.f32 %f1, 0f00000000;    // c00
    mov.f32 %f2, 0f00000000;    // c01
    mov.f32 %f3, 0f00000000;    // c10
    mov.f32 %f4, 0f00000000;    // c11

    mov.u32 %r18, 0;            // kt: K-tile cursor

    // ---- preload K tile 0 into pair 0 ----
    add.u32 %r19, %r18, %r4;    // a_col = kt + tx
    setp.lt.u32 %p3, %r19, %r2;
    setp.lt.u32 %p2, %r10, %r1;
    and.pred %p2, %p2, %p3;
    mov.f32 %f5, 0f00000000;
    @!%p2 bra P_A0;
    mad.lo.u32 %r20, %r10, %r2, %r19;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f5, [%rd5];
P_A0:
    add.u32 %r23, %r21, %r13;
    st.shared.f32 [%r23], %f5;

    setp.lt.u32 %p2, %r11, %r1;
    and.pred %p2, %p2, %p3;
    mov.f32 %f6, 0f00000000;
    @!%p2 bra P_A1;
    mad.lo.u32 %r20, %r11, %r2, %r19;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f6, [%rd5];
P_A1:
    add.u32 %r23, %r21, %r14;
    st.shared.f32 [%r23], %f6;

    add.u32 %r24, %r18, %r5;    // b_k = kt + ty
    setp.lt.u32 %p4, %r24, %r2;
    setp.lt.u32 %p2, %r8, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f7, 0f00000000;
    @!%p2 bra P_B0;
    mad.lo.u32 %r20, %r8, %r2, %r24;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f7, [%rd5];
P_B0:
    add.u32 %r23, %r22, %r16;
    st.shared.f32 [%r23], %f7;

    setp.lt.u32 %p2, %r9, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f8, 0f00000000;
    @!%p2 bra P_B1;
    mad.lo.u32 %r20, %r9, %r2, %r24;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f8, [%rd5];
P_B1:
    add.u32 %r23, %r22, %r17;
    st.shared.f32 [%r23], %f8;

    bar.sync 0;                 // pair 0 visible to all threads

LOOP:
    setp.ge.u32 %p1, %r18, %r2;
    @%p1 bra T_DONE;

    // Select the other pair (sA == tileA0 ? pair 1 : pair 0)
    setp.eq.u32 %p5, %r21, %r32;
    selp.u32 %r36, %r33, %r32, %p5;   // nA
    selp.u32 %r37, %r35, %r34, %p5;   // nB

    // Load tile kt+16 into the next pair when it exists
    add.u32 %r38, %r18, 16;           // kt_next
    setp.lt.u32 %p6, %r38, %r2;
    @!%p6 bra COMP;

    add.u32 %r19, %r38, %r4;    // a_col = kt_next + tx
    setp.lt.u32 %p3, %r19, %r2;
    setp.lt.u32 %p2, %r10, %r1;
    and.pred %p2, %p2, %p3;
    mov.f32 %f5, 0f00000000;
    @!%p2 bra L_A0;
    mad.lo.u32 %r20, %r10, %r2, %r19;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f5, [%rd5];
L_A0:
    add.u32 %r23, %r36, %r13;
    st.shared.f32 [%r23], %f5;

    setp.lt.u32 %p2, %r11, %r1;
    and.pred %p2, %p2, %p3;
    mov.f32 %f6, 0f00000000;
    @!%p2 bra L_A1;
    mad.lo.u32 %r20, %r11, %r2, %r19;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f6, [%rd5];
L_A1:
    add.u32 %r23, %r36, %r14;
    st.shared.f32 [%r23], %f6;

    add.u32 %r24, %r38, %r5;    // b_k = kt_next + ty
    setp.lt.u32 %p4, %r24, %r2;
    setp.lt.u32 %p2, %r8, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f7, 0f00000000;
    @!%p2 bra L_B0;
    mad.lo.u32 %r20, %r8, %r2, %r24;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f7, [%rd5];
L_B0:
    add.u32 %r23, %r37, %r16;
    st.shared.f32 [%r23], %f7;

    setp.lt.u32 %p2, %r9, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f8, 0f00000000;
    @!%p2 bra L_B1;
    mad.lo.u32 %r20, %r9, %r2, %r24;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f8, [%rd5];
L_B1:
    add.u32 %r23, %r37, %r17;
    st.shared.f32 [%r23], %f8;

COMP:
    // Compute tile kt from the current pair — identical to the single kernel's
    // inner loop (same addresses, same FMA order), so results stay bitwise
    // identical to the single-buffered kernel.
    mov.u32 %r25, 0;
K_LOOP:
    setp.ge.u32 %p1, %r25, 16;
    @%p1 bra K_DONE;

    shl.b32 %r26, %r5, 4;
    add.u32 %r26, %r26, %r25;
    shl.b32 %r26, %r26, 2;
    add.u32 %r27, %r21, %r26;
    ld.shared.f32 %f9, [%r27];
    add.u32 %r27, %r27, 1024;
    ld.shared.f32 %f10, [%r27];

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

    // Swap in the next pair and advance
    mov.u32 %r21, %r36;
    mov.u32 %r22, %r37;
    add.u32 %r18, %r18, 16;
    bra LOOP;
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

    // -----------------------------------------------------------------------
    // argmax_rows (Chunk L): per-row first-max index (DenseOps.ArgMaxRows).
    // out[row] = the smallest column index attaining the row maximum — ties
    // resolve to the FIRST index, matching the managed strict `>` scan. One
    // block per row (grid = rows); 256 threads stride the row tracking a local
    // (value, index), then combine through a shared tree reduction (larger value
    // wins; equal value -> smaller index). The barrier sits at the reconvergence
    // point (the chunk-K idiom). The index is written as u32 (callers bit-cast on
    // download).
    //
    // Params (storage order, offsets):
    //   [0]  u64 x    input (rows*dim floats)
    //   [8]  u64 out  u32 first-max index per row (rows entries)
    //   [16] u32 dim
    // -----------------------------------------------------------------------
    public const string ArgMaxRows = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry argmax_rows(
    .param .u64 paramX,
    .param .u64 paramOut,
    .param .u32 paramDim)
{
    .reg .pred %p<8>;
    .reg .u32 %r<28>;
    .reg .f32 %f<12>;
    .reg .u64 %rd<8>;

    .shared .align 4 .f32 redVal[256];
    .shared .align 4 .u32 redIdx[256];

    mov.u32 %r1, %ctaid.x;             // r1 = row
    mov.u32 %r2, %tid.x;               // r2 = tid

    ld.param.u32 %r3, [paramDim];
    ld.param.u64 %rd1, [paramX];

    // rowBase = row*dim ; xrow = &x[row*dim]
    mul.lo.u32 %r4, %r1, %r3;
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;

    // local best: val = -inf, idx = 0
    mov.f32 %f1, 0fFF800000;
    mov.u32 %r5, 0;

    // strided loop: d = tid; while d < dim: track first-max
    mov.u32 %r6, %r2;                  // r6 = d
    setp.ge.u32 %p1, %r6, %r3;
    @%p1 bra AM_DONE;
AM_LOOP:
    add.u32 %r7, %r4, %r6;             // rowBase + d
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];         // f2 = v
    setp.gt.f32 %p2, %f2, %f1;         // v > bestVal? (strict -> first max)
    @%p2 mov.f32 %f1, %f2;
    @%p2 mov.u32 %r5, %r6;
    add.u32 %r6, %r6, 256;
    setp.lt.u32 %p3, %r6, %r3;
    @%p3 bra AM_LOOP;
AM_DONE:

    // redVal[tid] = bestVal ; redIdx[tid] = bestIdx
    mov.u32 %r16, redVal;
    mov.u32 %r17, redIdx;
    shl.b32 %r8, %r2, 2;
    add.u32 %r9, %r16, %r8;
    st.shared.f32 [%r9], %f1;
    add.u32 %r9, %r17, %r8;
    st.shared.u32 [%r9], %r5;
    bar.sync 0;

    // tree reduction over (val, idx): larger val wins; equal val -> smaller idx.
    mov.u32 %r10, 128;
AM_REDUCE:
    setp.ge.u32 %p4, %r2, %r10;        // tid >= stride?
    @%p4 bra AM_REDUCE_SKIP;

    add.u32 %r11, %r2, %r10;           // tid + stride
    shl.b32 %r12, %r11, 2;
    shl.b32 %r13, %r2, 2;
    // A = (redVal[tid], redIdx[tid])
    add.u32 %r14, %r16, %r13;
    ld.shared.f32 %f3, [%r14];
    add.u32 %r14, %r17, %r13;
    ld.shared.u32 %r15, [%r14];
    // B = (redVal[tid+stride], redIdx[tid+stride])
    add.u32 %r14, %r16, %r12;
    ld.shared.f32 %f4, [%r14];
    add.u32 %r14, %r17, %r12;
    ld.shared.u32 %r18, [%r14];

    // default: pick A
    mov.f32 %f5, %f3;
    mov.u32 %r19, %r15;
    // if B > A: pick B
    setp.gt.f32 %p5, %f4, %f3;
    @%p5 mov.f32 %f5, %f4;
    @%p5 mov.u32 %r19, %r18;
    // if tie (A == B): pick the smaller index
    setp.eq.f32 %p6, %f3, %f4;
    @!%p6 bra AM_COMB_DONE;
    setp.lt.u32 %p7, %r18, %r15;       // idxB < idxA?
    @%p7 mov.f32 %f5, %f4;
    @%p7 mov.u32 %r19, %r18;
AM_COMB_DONE:
    add.u32 %r14, %r16, %r13;
    st.shared.f32 [%r14], %f5;
    add.u32 %r14, %r17, %r13;
    st.shared.u32 [%r14], %r19;

AM_REDUCE_SKIP:
    bar.sync 0;
    shr.u32 %r10, %r10, 1;
    setp.gt.u32 %p3, %r10, 0;
    @%p3 bra AM_REDUCE;

    // thread 0 writes redIdx[0] to out[row]
    ld.shared.u32 %r20, [%r17];
    setp.eq.u32 %p3, %r2, 0;
    @%p3 bra AM_WRITE;
    bra AM_END;
AM_WRITE:
    ld.param.u64 %rd6, [paramOut];
    mul.wide.u32 %rd7, %r1, 4;
    add.u64 %rd7, %rd6, %rd7;
    st.global.u32 [%rd7], %r20;
AM_END:
    ret;
}
""";

    /// <summary>
    /// conv1d_same_f32 — same-length 1-D convolution with zero padding k/2 (odd kernels),
    /// matching the managed ConvOps.Conv1dSame (the quant_resi Phi blend applied at every
    /// decode level) and the HIP conv1d_same_f32 (chunk O). x (length, inC) -> y (length,
    /// outC); w is torch nn.Conv1d layout (outC, inC, k); a null bias pointer means "no
    /// bias". One thread per output element (position, channel) with the SAME i-then-j
    /// accumulation order as the CPU oracle, so only FMA contraction can differ from it.
    /// Parameters: pointers x, w, bias, y (u64), then length, inC, outC, k (u32); grid =
    /// ceil(length*outC / 256).
    /// </summary>
    public const string Conv1dSameF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry conv1d_same_f32(
    .param .u64 paramX,
    .param .u64 paramW,
    .param .u64 paramBias,
    .param .u64 paramY,
    .param .u32 paramLength,
    .param .u32 paramInC,
    .param .u32 paramOutC,
    .param .u32 paramK)
{
    .reg .pred %p<8>;
    .reg .u32  %r<32>;
    .reg .f32  %f<16>;
    .reg .u64  %rd<24>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramW];
    ld.param.u64 %rd3, [paramBias];
    ld.param.u64 %rd4, [paramY];
    ld.param.u32 %r1, [paramLength];
    ld.param.u32 %r2, [paramInC];
    ld.param.u32 %r3, [paramOutC];
    ld.param.u32 %r4, [paramK];

    // tid = ctaid.x * 256 + tid.x
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    shl.b32 %r7, %r5, 8;
    add.u32 %r8, %r7, %r6;
    // total = length * outC; if (tid >= total) return
    mul.lo.u32 %r9, %r1, %r3;
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra CONV_DONE;

    // l = tid / outC; o = tid % outC
    div.u32 %r10, %r8, %r3;
    rem.u32 %r11, %r8, %r3;
    // pad = k / 2 (k positive)
    shr.u32 %r12, %r4, 1;

    // acc = (bias != null) ? bias[o] : 0.0f
    mov.u64 %rd9, 0;
    setp.eq.u64 %p2, %rd3, %rd9;
    @%p2 bra CONV_NO_BIAS;
    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.f32 %f1, [%rd11];
    mov.f32 %f2, %f1;
    bra CONV_BIAS_DONE;
CONV_NO_BIAS:
    mov.f32 %f2, 0f00000000;
CONV_BIAS_DONE:

    // wBase = o * inC * k
    mul.lo.u32 %r13, %r11, %r2;
    mul.lo.u32 %r14, %r13, %r4;

    // ---- i loop (input channels) ----
    mov.u32 %r15, 0;
CONV_I_LOOP:
    setp.ge.u32 %p3, %r15, %r2;
    @%p3 bra CONV_I_DONE;
    // wRow = wBase + i*k
    mul.lo.u32 %r16, %r15, %r4;
    add.u32 %r17, %r14, %r16;
    // ---- j loop (kernel taps) ----
    mov.u32 %r18, 0;
CONV_J_LOOP:
    setp.ge.u32 %p4, %r18, %r4;
    @%p4 bra CONV_J_DONE;
    // src = l + j - pad; accumulate when (unsigned)src < (unsigned)length
    add.u32 %r19, %r10, %r18;
    sub.u32 %r20, %r19, %r12;
    setp.lt.u32 %p5, %r20, %r1;
    @%p5 bra CONV_ACC;
    bra CONV_J_NEXT;
CONV_ACC:
    mul.lo.u32 %r21, %r20, %r2;
    add.u32 %r22, %r21, %r15;
    mul.wide.u32 %rd12, %r22, 4;
    add.u64 %rd13, %rd1, %rd12;
    ld.global.f32 %f3, [%rd13];
    add.u32 %r23, %r17, %r18;
    mul.wide.u32 %rd14, %r23, 4;
    add.u64 %rd15, %rd2, %rd14;
    ld.global.f32 %f4, [%rd15];
    fma.rn.f32 %f2, %f3, %f4, %f2;
CONV_J_NEXT:
    add.u32 %r18, %r18, 1;
    bra CONV_J_LOOP;
CONV_J_DONE:
    add.u32 %r15, %r15, 1;
    bra CONV_I_LOOP;
CONV_I_DONE:
    // y[l*outC + o] = acc
    mul.lo.u32 %r24, %r10, %r3;
    add.u32 %r25, %r24, %r11;
    mul.wide.u32 %rd16, %r25, 4;
    add.u64 %rd17, %rd4, %rd16;
    st.global.f32 [%rd17], %f2;
CONV_DONE:
    ret;
}
""";

    /// <summary>
    /// interpolate_linear_f32 — linear interpolation along the length axis (torch
    /// interpolate mode="linear", align_corners=False), matching the managed
    /// ResampleOps.InterpolateLinear and the HIP interpolate_linear_f32 (chunk P): x
    /// (fromLen, channels) -> y (toLen, channels), packed row-major fp32. Source coordinate
    /// src = (d+0.5)*scale - 0.5 with scale = fromLen/toLen, clamped at the left edge; the
    /// last source row is clamped when lo >= fromLen-1. One thread per output element
    /// (position, channel); grid = ceil(toLen*channels / 256). Parameters: pointers x, y
    /// (u64), then fromLen, toLen, channels (u32). Linear interpolation is continuous in
    /// src, so only FMA contraction can drift vs the CPU oracle (by ~slope*ulp).
    /// </summary>
    public const string InterpolateLinearF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry interpolate_linear_f32(
    .param .u64 paramX,
    .param .u64 paramY,
    .param .u32 paramFromLen,
    .param .u32 paramToLen,
    .param .u32 paramChannels)
{
    .reg .pred %p<6>;
    .reg .u32  %r<32>;
    .reg .f32  %f<16>;
    .reg .u64  %rd<24>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramY];
    ld.param.u32 %r1, [paramFromLen];
    ld.param.u32 %r2, [paramToLen];
    ld.param.u32 %r3, [paramChannels];

    // tid = ctaid.x * 256 + tid.x
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    shl.b32 %r6, %r4, 8;
    add.u32 %r7, %r6, %r5;
    // total = toLen * channels; if (tid >= total) return
    mul.lo.u32 %r8, %r2, %r3;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra LIN_DONE;

    // d = tid / channels; c = tid % channels
    div.u32 %r9, %r7, %r3;
    rem.u32 %r10, %r7, %r3;

    // scale = (float)fromLen / (float)toLen
    cvt.rn.f32.u32 %f1, %r1;
    cvt.rn.f32.u32 %f2, %r2;
    div.rn.f32 %f3, %f1, %f2;

    // src = (d + 0.5f) * scale - 0.5f, clamped at 0
    cvt.rn.f32.u32 %f4, %r9;
    add.f32 %f5, %f4, 0f3F000000;
    mul.f32 %f5, %f5, %f3;
    sub.f32 %f5, %f5, 0f3F000000;
    mov.f32 %f6, 0f00000000;
    setp.lt.f32 %p2, %f5, %f6;
    @%p2 mov.f32 %f5, %f6;

    // lo = (int)src (src >= 0, so truncate = floor)
    cvt.rzi.u32.f32 %r11, %f5;
    // if (lo >= fromLen - 1) clamp to the last source row
    sub.u32 %r12, %r1, 1;
    setp.ge.u32 %p3, %r11, %r12;
    @%p3 bra LIN_LAST;

    // lam = src - (float)lo
    cvt.rn.f32.u32 %f7, %r11;
    sub.f32 %f8, %f5, %f7;
    // y = (1-lam)*x[lo*channels+c] + lam*x[(lo+1)*channels+c]
    mul.lo.u32 %r13, %r11, %r3;
    add.u32 %r14, %r13, %r10;
    mul.wide.u32 %rd3, %r14, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f9, [%rd4];
    add.u32 %r15, %r11, 1;
    mul.lo.u32 %r16, %r15, %r3;
    add.u32 %r17, %r16, %r10;
    mul.wide.u32 %rd5, %r17, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f10, [%rd6];
    mov.f32 %f11, 0f3F800000;
    sub.f32 %f11, %f11, %f8;
    mul.f32 %f11, %f11, %f9;
    mul.f32 %f12, %f8, %f10;
    add.f32 %f11, %f11, %f12;
    bra LIN_STORE;
LIN_LAST:
    // y = x[(fromLen-1)*channels + c]
    mul.lo.u32 %r18, %r12, %r3;
    add.u32 %r19, %r18, %r10;
    mul.wide.u32 %rd7, %r19, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f11, [%rd8];
LIN_STORE:
    // y[d*channels + c]
    mul.lo.u32 %r20, %r9, %r3;
    add.u32 %r21, %r20, %r10;
    mul.wide.u32 %rd9, %r21, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f11;
LIN_DONE:
    ret;
}
""";

    /// <summary>
    /// interpolate_area_f32 — adaptive area average along the length axis (torch
    /// interpolate mode="area"), matching the managed ResampleOps.InterpolateArea and the
    /// HIP interpolate_area_f32 (chunk P): bins are start = floor(d*fromLen/toLen), end =
    /// ceil((d+1)*fromLen/toLen) with a never-empty guard (end = start+1 when they collide,
    /// the out > in case), each output the bin mean. Bin bounds use 64-bit integer math
    /// exactly like the CPU oracle. One thread per output element (position, channel); grid =
    /// ceil(toLen*channels / 256). Parameters: pointers x, y (u64), then fromLen, toLen,
    /// channels (u32). The per-channel sum runs in the same sequential order as the oracle.
    /// </summary>
    public const string InterpolateAreaF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry interpolate_area_f32(
    .param .u64 paramX,
    .param .u64 paramY,
    .param .u32 paramFromLen,
    .param .u32 paramToLen,
    .param .u32 paramChannels)
{
    .reg .pred %p<6>;
    .reg .u32  %r<32>;
    .reg .f32  %f<16>;
    .reg .u64  %rd<24>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramY];
    ld.param.u32 %r1, [paramFromLen];
    ld.param.u32 %r2, [paramToLen];
    ld.param.u32 %r3, [paramChannels];

    // tid = ctaid.x * 256 + tid.x
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    shl.b32 %r6, %r4, 8;
    add.u32 %r7, %r6, %r5;
    // total = toLen * channels; if (tid >= total) return
    mul.lo.u32 %r8, %r2, %r3;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra AREA_DONE;

    // d = tid / channels; c = tid % channels
    div.u32 %r9, %r7, %r3;
    rem.u32 %r10, %r7, %r3;

    // start = (u64)d * fromLen / toLen  (64-bit bin math, like the oracle)
    mul.wide.u32 %rd3, %r9, %r1;
    cvt.u64.u32 %rd4, %r2;
    div.u64 %rd5, %rd3, %rd4;
    cvt.u32.u64 %r11, %rd5;

    // endNum = ((u64)d + 1) * fromLen + toLen - 1 ; end = endNum / toLen
    add.u32 %r12, %r9, 1;
    mul.wide.u32 %rd6, %r12, %r1;
    sub.u32 %r13, %r2, 1;
    cvt.u64.u32 %rd7, %r13;
    add.u64 %rd6, %rd6, %rd7;
    div.u64 %rd8, %rd6, %rd4;
    cvt.u32.u64 %r14, %rd8;

    // never-empty guard: if (end <= start) end = start + 1
    setp.le.u32 %p2, %r14, %r11;
    @%p2 add.u32 %r14, %r11, 1;

    // inv = 1.0f / (float)(end - start)
    sub.u32 %r15, %r14, %r11;
    cvt.rn.f32.u32 %f1, %r15;
    mov.f32 %f2, 0f3F800000;
    div.rn.f32 %f3, %f2, %f1;

    // sum = 0; for l in [start, end): sum += x[l*channels + c]
    mov.f32 %f4, 0f00000000;
    mov.u32 %r16, %r11;
AREA_LOOP:
    setp.ge.u32 %p3, %r16, %r14;
    @%p3 bra AREA_SUM_DONE;
    mul.lo.u32 %r17, %r16, %r3;
    add.u32 %r18, %r17, %r10;
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.f32 %f5, [%rd10];
    add.f32 %f4, %f4, %f5;
    add.u32 %r16, %r16, 1;
    bra AREA_LOOP;
AREA_SUM_DONE:
    // y[d*channels + c] = sum * inv
    mul.f32 %f4, %f4, %f3;
    mul.lo.u32 %r19, %r9, %r3;
    add.u32 %r20, %r19, %r10;
    mul.wide.u32 %rd11, %r20, 4;
    add.u64 %rd11, %rd2, %rd11;
    st.global.f32 [%rd11], %f4;
AREA_DONE:
    ret;
}
""";

    /// <summary>
    /// matmul_transposed_b_f32 — the transposed-B GEMM (DenseOps.MatMulTransposedB): c (m,n) with
    /// c[i,j] = dot(a row i, b row j), a (m,k) and b (n,k) row-major fp32. This single shape is BOTH
    /// the attention-score pattern (q @ k^T at head_dim 64) AND the Linear pattern (y = x @ W^T with
    /// the torch weight stored [out_features, in_features]) — the most-used GEMM in the decode
    /// ladder. Mirrors the HIP matmul_transposed_b_f32 (chunk Q): one thread per output element
    /// (i, j); grid = ceil(m*n / 256). The managed oracle accumulates with an 8-lane
    /// Vector.FusedMultiplyAdd dot, so the sequential in-kernel dot differs only by FMA rounding —
    /// the parity gate is a tolerance, not bitwise. Parameters: pointers a, b, c (u64), then m, k, n
    /// (u32).
    /// </summary>
    public const string MatMulTransposedBF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry matmul_transposed_b_f32(
    .param .u64 paramA,
    .param .u64 paramB,
    .param .u64 paramC,
    .param .u32 paramM,
    .param .u32 paramK,
    .param .u32 paramN)
{
    .reg .pred %p<8>;
    .reg .u32  %r<32>;
    .reg .f32  %f<16>;
    .reg .u64  %rd<24>;

    ld.param.u64 %rd1, [paramA];
    ld.param.u64 %rd2, [paramB];
    ld.param.u64 %rd3, [paramC];
    ld.param.u32 %r1, [paramM];
    ld.param.u32 %r2, [paramK];
    ld.param.u32 %r3, [paramN];

    // tid = ctaid.x * 256 + tid.x
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    shl.b32 %r7, %r5, 8;
    add.u32 %r8, %r7, %r6;
    // total = m * n; if (tid >= total) return
    mul.lo.u32 %r9, %r1, %r3;
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra MATMUL_DONE;

    // i = tid / n; j = tid % n
    div.u32 %r10, %r8, %r3;
    rem.u32 %r11, %r8, %r3;

    // acc = 0.0f
    mov.f32 %f3, 0f00000000;

    // ---- kk loop ----
    mov.u32 %r12, 0;
MATMUL_KK_LOOP:
    setp.ge.u32 %p2, %r12, %r2;
    @%p2 bra MATMUL_KK_DONE;
    // aVal = a[i*k + kk]
    mul.lo.u32 %r13, %r10, %r2;
    add.u32 %r14, %r13, %r12;
    mul.wide.u32 %rd4, %r14, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    // bVal = b[j*k + kk]
    mul.lo.u32 %r15, %r11, %r2;
    add.u32 %r16, %r15, %r12;
    mul.wide.u32 %rd6, %r16, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f2, [%rd7];
    // acc = fma(aVal, bVal, acc)
    fma.rn.f32 %f3, %f1, %f2, %f3;
    // kk++
    add.u32 %r12, %r12, 1;
    bra MATMUL_KK_LOOP;
MATMUL_KK_DONE:

    // c[i*n + j] = acc
    mul.lo.u32 %r17, %r10, %r3;
    add.u32 %r18, %r17, %r11;
    mul.wide.u32 %rd8, %r18, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f3;
MATMUL_DONE:
    ret;
}
""";

    /// <summary>
    /// matmul_transposed_b_f32_tiled — shared-memory-tiled transposed-B GEMM (chunk AA):
    /// c (m,n) with c[i,j] = dot(a row i, b row j), a is (m,k) and b is (n,k) row-major
    /// fp32 — the same contract as the naive matmul_transposed_b_f32, but each 256-thread
    /// block computes a 32x32 output tile (2x2 register sub-tiles per thread) with K
    /// stepped by 16 through shared memory, amortizing global loads ~16x. The only
    /// semantic difference is the accumulation order (k-tile + 2x2 blocking), so results
    /// differ from the naive kernel only at FMA-rounding level. Structurally a mirror of
    /// sgemm_f32_nn_tiled; the single semantic change is the B-load address (b is [n, k]
    /// row-major, so the tile's B-side reads are strided by k and the shared tile absorbs
    /// the transpose). Parameters: pointers a, b, c (u64), then m, k, n (u32) — the same
    /// byte layout as GpuGemmOps. Launched with grid (ceil(N/32), ceil(M/32)) and 256
    /// threads.
    /// </summary>
    public const string MatMulTransposedBF32Tiled = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry matmul_transposed_b_f32_tiled(
    .param .u64 paramA,
    .param .u64 paramB,
    .param .u64 paramC,
    .param .u32 paramM,
    .param .u32 paramK,
    .param .u32 paramN)
{
    .shared .align 4 .f32 tileA[512]; // [32][16]: A rows x K-step
    .shared .align 4 .f32 tileB[512]; // [16][32]: K-step x B rows (= C cols)

    .reg .pred  %p<6>;
    .reg .u32   %r<34>;
    .reg .f32   %f<14>;
    .reg .u64   %rd<10>;

    ld.param.u64 %rd1, [paramA];
    ld.param.u64 %rd2, [paramB];
    ld.param.u64 %rd3, [paramC];
    ld.param.u32 %r1, [paramM];
    ld.param.u32 %r2, [paramK];
    ld.param.u32 %r3, [paramN];

    mov.u32 %r4, %tid.x;       // 0..255 (1D block, 16x16)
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

    // B[col0, t+ty] -> tileB[ty][tx] — TN layout: b is [n, k] row-major, so the
    // address is col0*k + (t+ty); reads are strided by k and the shared tile
    // absorbs the transpose (zero-filled out of bounds)
    add.u32 %r24, %r18, %r5;    // b_k = t + ty
    setp.lt.u32 %p4, %r24, %r2;
    setp.lt.u32 %p2, %r8, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f7, 0f00000000;
    @!%p2 bra S_B0;
    mad.lo.u32 %r20, %r8, %r2, %r24;
    mul.wide.u32 %rd4, %r20, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f7, [%rd5];
S_B0:
    add.u32 %r23, %r22, %r16;
    st.shared.f32 [%r23], %f7;

    // B[col1, t+ty] -> tileB[ty][tx+16]
    setp.lt.u32 %p2, %r9, %r3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f8, 0f00000000;
    @!%p2 bra S_B1;
    mad.lo.u32 %r20, %r9, %r2, %r24;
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
    /// conv_transpose1d_strided_f32 — strided transposed 1-D convolution WITHOUT padding,
    /// matching the managed ConvOps.ConvTranspose1dStrided (the learned level-0 upsampler
    /// that maps the single level-0 query — length 1 — up to the full context with k =
    /// stride) and the HIP conv_transpose1d_strided_f32 (chunk R). x (inLength, inC) ->
    /// y (outLength, outC) with outLength = (inLength-1)*stride + k; w is torch
    /// nn.ConvTranspose1d layout (inC, outC, k); a null bias pointer means "no bias".
    /// One thread per output element (position p, channel o) GATHERS every (input
    /// position i, tap j) with i*stride + j == p — tap j = p - i*stride, skipped when
    /// outside [0, k) via the wrapping-u32 unsigned check — and accumulates x[i*inC+c] *
    /// w[(c*outC+o)*k + j] over the input channels in the SAME i-then-c order as the CPU
    /// oracle, so only FMA contraction can differ. Parameters: pointers x, w, bias, y
    /// (u64), then inLength, inC, stride, outC, k, outLength (u32); grid =
    /// ceil(outLength*outC / 256).
    /// </summary>
    public const string ConvTranspose1dStridedF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry conv_transpose1d_strided_f32(
    .param .u64 paramX,
    .param .u64 paramW,
    .param .u64 paramBias,
    .param .u64 paramY,
    .param .u32 paramInLength,
    .param .u32 paramInC,
    .param .u32 paramStride,
    .param .u32 paramOutC,
    .param .u32 paramK,
    .param .u32 paramOutLength)
{
    .reg .pred %p<8>;
    .reg .u32  %r<32>;
    .reg .f32  %f<16>;
    .reg .u64  %rd<24>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramW];
    ld.param.u64 %rd3, [paramBias];
    ld.param.u64 %rd4, [paramY];
    ld.param.u32 %r1, [paramInLength];
    ld.param.u32 %r2, [paramInC];
    ld.param.u32 %r3, [paramStride];
    ld.param.u32 %r4, [paramOutC];
    ld.param.u32 %r5, [paramK];
    ld.param.u32 %r6, [paramOutLength];

    // tid = ctaid.x * 256 + tid.x
    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %tid.x;
    shl.b32 %r9, %r7, 8;
    add.u32 %r10, %r9, %r8;
    // total = outLength * outC; if (tid >= total) return
    mul.lo.u32 %r11, %r6, %r4;
    setp.ge.u32 %p1, %r10, %r11;
    @%p1 bra CONVTRANS_DONE;

    // p = tid / outC; o = tid % outC
    div.u32 %r12, %r10, %r4;
    rem.u32 %r13, %r10, %r4;

    // acc = (bias != null) ? bias[o] : 0.0f
    mov.u64 %rd5, 0;
    setp.eq.u64 %p2, %rd3, %rd5;
    @%p2 bra CONVTRANS_NO_BIAS;
    mul.wide.u32 %rd6, %r13, 4;
    add.u64 %rd7, %rd3, %rd6;
    ld.global.f32 %f1, [%rd7];
    mov.f32 %f2, %f1;
    bra CONVTRANS_BIAS_DONE;
CONVTRANS_NO_BIAS:
    mov.f32 %f2, 0f00000000;
CONVTRANS_BIAS_DONE:

    // ---- i loop (input positions) ----
    mov.u32 %r14, 0;
CONVTRANS_I_LOOP:
    setp.ge.u32 %p3, %r14, %r1;
    @%p3 bra CONVTRANS_I_DONE;
    // j = p - i*stride; wrapping u32 — a negative j becomes a huge unsigned
    // value that fails the (unsigned)j < k check below, exactly mirroring
    // the HIP `j < 0 || j >= k` skip
    mul.lo.u32 %r15, %r14, %r3;
    sub.u32 %r16, %r12, %r15;
    setp.lt.u32 %p4, %r16, %r5;
    @%p4 bra CONVTRANS_C_LOOP;
    bra CONVTRANS_I_NEXT;

    // ---- c loop (input channels), the oracle's i-then-c accumulation order ----
CONVTRANS_C_LOOP:
    mov.u32 %r17, 0;
CONVTRANS_C_INNER:
    setp.ge.u32 %p5, %r17, %r2;
    @%p5 bra CONVTRANS_I_NEXT;
    // xVal = x[i*inC + c]
    mul.lo.u32 %r18, %r14, %r2;
    add.u32 %r19, %r18, %r17;
    mul.wide.u32 %rd8, %r19, 4;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.f32 %f3, [%rd9];
    // wVal = w[(c*outC + o)*k + j]
    mul.lo.u32 %r20, %r17, %r4;
    add.u32 %r21, %r20, %r13;
    mul.lo.u32 %r22, %r21, %r5;
    add.u32 %r23, %r22, %r16;
    mul.wide.u32 %rd10, %r23, 4;
    add.u64 %rd11, %rd2, %rd10;
    ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r17, %r17, 1;
    bra CONVTRANS_C_INNER;

CONVTRANS_I_NEXT:
    add.u32 %r14, %r14, 1;
    bra CONVTRANS_I_LOOP;
CONVTRANS_I_DONE:
    // y[p*outC + o] = acc
    mul.lo.u32 %r24, %r12, %r4;
    add.u32 %r25, %r24, %r13;
    mul.wide.u32 %rd12, %r25, 4;
    add.u64 %rd13, %rd4, %rd12;
    st.global.f32 [%rd13], %f2;
CONVTRANS_DONE:
    ret;
}
""";

    /// <summary>
    /// conv1d_strided_f32 — strided 1-D convolution WITHOUT padding, matching the
    /// managed ConvOps.Conv1dStrided (the learned level-0 downsampler that maps the
    /// 89-token level-0 context down to the single level-0 query with k = stride in
    /// coarse-to-fine models) and extending the Conv1dSame parameter contract with
    /// stride and outLength. x (length, inC) -> y (outLength, outC) with
    /// outLength = (length - k) / stride + 1; w is torch nn.Conv1d layout
    /// (outC, inC, k); a null bias pointer means "no bias". One thread per output
    /// element (position p, channel o): acc = bias[o], then the oracle's
    /// i-then-j accumulation — x[(p*stride + j)*inC + i] * w[(o*inC + i)*k + j]
    /// over the input channels i and the kernel taps j — so only FMA contraction
    /// can differ. Every index is in range by construction (no padding, no
    /// overlap past the input), so no bounds-check branch is needed. Parameters:
    /// pointers x, w, bias, y (u64), then length, inC, outC, k, stride, outLength
    /// (u32); grid = ceil(outLength*outC / 256).
    /// </summary>
    public const string Conv1dStridedF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry conv1d_strided_f32(
    .param .u64 paramX,
    .param .u64 paramW,
    .param .u64 paramBias,
    .param .u64 paramY,
    .param .u32 paramLength,
    .param .u32 paramInC,
    .param .u32 paramOutC,
    .param .u32 paramK,
    .param .u32 paramStride,
    .param .u32 paramOutLength)
{
    .reg .pred %p<8>;
    .reg .u32  %r<32>;
    .reg .f32  %f<16>;
    .reg .u64  %rd<24>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramW];
    ld.param.u64 %rd3, [paramBias];
    ld.param.u64 %rd4, [paramY];
    ld.param.u32 %r1, [paramLength];
    ld.param.u32 %r2, [paramInC];
    ld.param.u32 %r3, [paramOutC];
    ld.param.u32 %r4, [paramK];
    ld.param.u32 %r5, [paramStride];
    ld.param.u32 %r6, [paramOutLength];

    // tid = ctaid.x * 256 + tid.x
    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %tid.x;
    shl.b32 %r9, %r7, 8;
    add.u32 %r10, %r9, %r8;
    // total = outLength * outC; if (tid >= total) return
    mul.lo.u32 %r11, %r6, %r3;
    setp.ge.u32 %p1, %r10, %r11;
    @%p1 bra CONVSTRID_DONE;

    // p = tid / outC; o = tid % outC
    div.u32 %r12, %r10, %r3;
    rem.u32 %r13, %r10, %r3;

    // acc = (bias != null) ? bias[o] : 0.0f
    mov.u64 %rd5, 0;
    setp.eq.u64 %p2, %rd3, %rd5;
    @%p2 bra CONVSTRID_NO_BIAS;
    mul.wide.u32 %rd6, %r13, 4;
    add.u64 %rd7, %rd3, %rd6;
    ld.global.f32 %f1, [%rd7];
    mov.f32 %f2, %f1;
    bra CONVSTRID_BIAS_DONE;
CONVSTRID_NO_BIAS:
    mov.f32 %f2, 0f00000000;
CONVSTRID_BIAS_DONE:

    // basePos = p * stride
    mul.lo.u32 %r14, %r12, %r5;

    // ---- i loop (input channels), the oracle's outer loop ----
    mov.u32 %r15, 0;
CONVSTRID_I_LOOP:
    setp.ge.u32 %p3, %r15, %r2;
    @%p3 bra CONVSTRID_I_DONE;
    // ---- j loop (kernel taps), the oracle's inner loop ----
    mov.u32 %r16, 0;
CONVSTRID_J_LOOP:
    setp.ge.u32 %p4, %r16, %r4;
    @%p4 bra CONVSTRID_I_NEXT;
    // xVal = x[(basePos + j) * inC + i]
    add.u32 %r17, %r14, %r16;
    mul.lo.u32 %r18, %r17, %r2;
    add.u32 %r19, %r18, %r15;
    mul.wide.u32 %rd8, %r19, 4;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.f32 %f3, [%rd9];
    // wVal = w[(o * inC + i) * k + j]
    mul.lo.u32 %r20, %r13, %r2;
    add.u32 %r21, %r20, %r15;
    mul.lo.u32 %r22, %r21, %r4;
    add.u32 %r23, %r22, %r16;
    mul.wide.u32 %rd10, %r23, 4;
    add.u64 %rd11, %rd2, %rd10;
    ld.global.f32 %f4, [%rd11];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r16, %r16, 1;
    bra CONVSTRID_J_LOOP;
CONVSTRID_I_NEXT:
    add.u32 %r15, %r15, 1;
    bra CONVSTRID_I_LOOP;
CONVSTRID_I_DONE:
    // y[p * outC + o] = acc
    mul.lo.u32 %r24, %r12, %r3;
    add.u32 %r25, %r24, %r13;
    mul.wide.u32 %rd12, %r25, 4;
    add.u64 %rd13, %rd4, %rd12;
    st.global.f32 [%rd13], %f2;
CONVSTRID_DONE:
    ret;
}
""";

    /// <summary>
    /// bias_add_f32 — out[tid] = g[tid] + bias[tid % cols]: the Linear tail the
    /// decode ladder needs beside the GEMMs (every DenseOps.Linear is a
    /// transposed-B GEMM plus a per-column bias add). One thread per element;
    /// out may alias g (in-place). Parameters: pointers g, bias, out (u64),
    /// then rows, cols (u32).
    /// </summary>
    public const string BiasAddF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry bias_add_f32(
    .param .u64 paramG,
    .param .u64 paramBias,
    .param .u64 paramOut,
    .param .u32 paramRows,
    .param .u32 paramCols)
{
    .reg .pred  %p<2>;
    .reg .u32   %r<12>;
    .reg .f32   %f<4>;
    .reg .u64   %rd<16>;

    ld.param.u64 %rd1, [paramG];
    ld.param.u64 %rd2, [paramBias];
    ld.param.u64 %rd3, [paramOut];
    ld.param.u32 %r1, [paramRows];
    ld.param.u32 %r2, [paramCols];

    // tid = blockIdx.x * 256 + threadIdx.x
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shl.b32 %r5, %r3, 8;
    add.u32 %r6, %r5, %r4;

    // total = rows * cols; if (tid >= total) return
    mul.lo.u32 %r7, %r1, %r2;
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra BIASADD_DONE;

    // c = tid % cols; biasVal = bias[c]
    rem.u32 %r8, %r6, %r2;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f1, [%rd5];

    // out[tid] = g[tid] + biasVal (load-before-store; out == g is safe)
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f2, [%rd7];
    add.f32 %f3, %f2, %f1;
    add.u64 %rd8, %rd3, %rd6;
    st.global.f32 [%rd8], %f3;
BIASADD_DONE:
    ret;
}
""";

    /// <summary>
    /// scale_f32 — out[i] = alpha * x[i]: the soft-embedding temperature scale
    /// (logits / softTemperature with alpha = 1/T exact for T = 4). One thread
    /// per element. Parameters: pointers x, out (u64), then count (u32), alpha
    /// (f32).
    /// </summary>
    public const string ScaleF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry scale_f32(
    .param .u64 paramX,
    .param .u64 paramOut,
    .param .u32 paramCount,
    .param .f32 paramAlpha)
{
    .reg .pred  %p<2>;
    .reg .u32   %r<8>;
    .reg .f32   %f<4>;
    .reg .u64   %rd<8>;

    ld.param.u64 %rd1, [paramX];
    ld.param.u64 %rd2, [paramOut];
    ld.param.u32 %r1, [paramCount];
    ld.param.f32 %f1, [paramAlpha];

    // tid = blockIdx.x * 256 + threadIdx.x; if (tid >= count) return
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shl.b32 %r4, %r2, 8;
    add.u32 %r5, %r4, %r3;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra SCALE_DONE;

    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    mul.f32 %f3, %f2, %f1;
    st.global.f32 [%rd5], %f3;
SCALE_DONE:
    ret;
}
""";

    /// <summary>
    /// affine2_f32 — out = a * alpha + b * beta via fma(b, beta, 0) then
    /// fma(a, alpha, that): ONE kernel for the decode ladder's three two-input
    /// blends — the residual add (1,1), the Phi blend (0.5, 0.5) and the
    /// attention-score scale+mask (0.125, 1). With the ladder's exact
    /// power-of-two constants both multiplies are exact, so the chain rounds
    /// exactly once per element — bitwise equal to the managed oracles. One
    /// thread per element; out may alias a or b. Parameters: pointers a, b, out
    /// (u64), then count (u32), alpha (f32), beta (f32).
    /// </summary>
    public const string Affine2F32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry affine2_f32(
    .param .u64 paramA,
    .param .u64 paramB,
    .param .u64 paramOut,
    .param .u32 paramCount,
    .param .f32 paramAlpha,
    .param .f32 paramBeta)
{
    .reg .pred  %p<2>;
    .reg .u32   %r<8>;
    .reg .f32   %f<6>;
    .reg .u64   %rd<8>;

    ld.param.u64 %rd1, [paramA];
    ld.param.u64 %rd2, [paramB];
    ld.param.u64 %rd3, [paramOut];
    ld.param.u32 %r1, [paramCount];
    ld.param.f32 %f1, [paramAlpha];
    ld.param.f32 %f2, [paramBeta];

    // tid = blockIdx.x * 256 + threadIdx.x; if (tid >= count) return
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shl.b32 %r4, %r2, 8;
    add.u32 %r5, %r4, %r3;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra AFFINE2_DONE;

    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f3, [%rd5];
    ld.global.f32 %f4, [%rd6];

    // t = b * beta (exact for power-of-two beta); out = a * alpha + t
    fma.rn.f32 %f5, %f4, %f2, 0f00000000;
    fma.rn.f32 %f3, %f3, %f1, %f5;
    st.global.f32 [%rd7], %f3;
AFFINE2_DONE:
    ret;
}
""";

    /// <summary>
    /// head_gather_f32 — dst[r, c] = src[r, colOff + c]: the per-head QKV
    /// extraction out of the fused (rows, 3*G) Qkv buffer (one 64-wide column
    /// slice per head). One thread per output element; grid =
    /// ceil(rows*cols / 256). Parameters: pointers src, dst (u64), then rows,
    /// srcRowStride, colOff, cols (u32).
    /// </summary>
    public const string HeadGatherF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry head_gather_f32(
    .param .u64 paramSrc,
    .param .u64 paramDst,
    .param .u32 paramRows,
    .param .u32 paramSrcRowStride,
    .param .u32 paramColOff,
    .param .u32 paramCols)
{
    .reg .pred  %p<2>;
    .reg .u32   %r<16>;
    .reg .f32   %f<4>;
    .reg .u64   %rd<8>;

    ld.param.u64 %rd1, [paramSrc];
    ld.param.u64 %rd2, [paramDst];
    ld.param.u32 %r1, [paramRows];
    ld.param.u32 %r2, [paramSrcRowStride];
    ld.param.u32 %r3, [paramColOff];
    ld.param.u32 %r4, [paramCols];

    // tid = blockIdx.x * 256 + threadIdx.x
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    shl.b32 %r7, %r5, 8;
    add.u32 %r8, %r7, %r6;

    // total = rows * cols; if (tid >= total) return
    mul.lo.u32 %r9, %r1, %r4;
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra HEADGATHER_DONE;

    // r = tid / cols; c = tid % cols; srcIdx = r*srcRowStride + colOff + c
    div.u32 %r10, %r8, %r4;
    rem.u32 %r11, %r8, %r4;
    mul.lo.u32 %r12, %r10, %r2;
    add.u32 %r13, %r12, %r3;
    add.u32 %r13, %r13, %r11;
    mul.wide.u32 %rd3, %r13, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];

    // dst[tid] = val
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
HEADGATHER_DONE:
    ret;
}
""";

    /// <summary>
    /// head_scatter_f32 — dst[r, colOff + c] = src[r, c]: the per-head context
    /// write-back into the fused (rows, G) AttnOut buffer (inverse of
    /// head_gather). One thread per output element; grid =
    /// ceil(rows*cols / 256). Parameters: pointers src, dst (u64), then rows,
    /// dstRowStride, colOff, cols (u32).
    /// </summary>
    public const string HeadScatterF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry head_scatter_f32(
    .param .u64 paramSrc,
    .param .u64 paramDst,
    .param .u32 paramRows,
    .param .u32 paramDstRowStride,
    .param .u32 paramColOff,
    .param .u32 paramCols)
{
    .reg .pred  %p<2>;
    .reg .u32   %r<16>;
    .reg .f32   %f<4>;
    .reg .u64   %rd<8>;

    ld.param.u64 %rd1, [paramSrc];
    ld.param.u64 %rd2, [paramDst];
    ld.param.u32 %r1, [paramRows];
    ld.param.u32 %r2, [paramDstRowStride];
    ld.param.u32 %r3, [paramColOff];
    ld.param.u32 %r4, [paramCols];

    // tid = blockIdx.x * 256 + threadIdx.x
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    shl.b32 %r7, %r5, 8;
    add.u32 %r8, %r7, %r6;

    // total = rows * cols; if (tid >= total) return
    mul.lo.u32 %r9, %r1, %r4;
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra HEADSCATTER_DONE;

    // r = tid / cols; c = tid % cols; src element index is tid itself
    div.u32 %r10, %r8, %r4;
    rem.u32 %r11, %r8, %r4;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];

    // dstIdx = r*dstRowStride + colOff + c
    mul.lo.u32 %r12, %r10, %r2;
    add.u32 %r13, %r12, %r3;
    add.u32 %r13, %r13, %r11;
    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
HEADSCATTER_DONE:
    ret;
}
""";

    /// <summary>
    /// copy_block_f32 — dst[dstOff + i] = src[srcOff + i]: the flat block copy
    /// the ladder needs where GpuBuffer has no slicing (sequence assembly from
    /// prefix/level halves, head-row extraction out of the final LayerNorm
    /// output, trajectory snapshots). Offsets are float counts. One thread per
    /// element; grid = ceil(count / 256). Parameters: pointers src, dst (u64),
    /// then srcOff (u32), dstOff (u32), count (u32).
    /// </summary>
    public const string CopyBlockF32 = """
.version 7.0
.target sm_60
.address_size 64

.visible .entry copy_block_f32(
    .param .u64 paramSrc,
    .param .u32 paramSrcOff,
    .param .u64 paramDst,
    .param .u32 paramDstOff,
    .param .u32 paramCount)
{
    .reg .pred  %p<2>;
    .reg .u32   %r<12>;
    .reg .f32   %f<4>;
    .reg .u64   %rd<8>;

    ld.param.u64 %rd1, [paramSrc];
    ld.param.u32 %r1, [paramSrcOff];
    ld.param.u64 %rd2, [paramDst];
    ld.param.u32 %r2, [paramDstOff];
    ld.param.u32 %r3, [paramCount];

    // tid = blockIdx.x * 256 + threadIdx.x; if (tid >= count) return
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    shl.b32 %r6, %r4, 8;
    add.u32 %r7, %r6, %r5;
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra COPYBLOCK_DONE;

    add.u32 %r8, %r7, %r1;
    add.u32 %r9, %r7, %r2;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
COPYBLOCK_DONE:
    ret;
}
""";
}