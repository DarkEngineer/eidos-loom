namespace EidosLoom.Gpu;

/// <summary>
/// Hand-written PTX kernel sources (chunk G). PTX is TEXT — the user-installed NVIDIA
/// driver JIT-compiles it at module load, so EidosLoom bundles no native binaries and
/// needs no CUDA toolkit. .version/.target are deliberately conservative (PTX ISA 7.0 /
/// sm_60): any driver from 2020 onward JIT-compiles it for newer architectures.
/// </summary>
internal static class PtxSources
{
    /// <summary>
    /// sgemm_f32_nn — C[M,N] = A[M,K] · B[K,N], all row-major fp32, one thread per output
    /// element with a serial k-loop. Naive on purpose: correctness first (chunk G); tiled
    /// and batched variants land with G3. Parameters: pointers A, B, C (u64), then M, N, K (u32).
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
}