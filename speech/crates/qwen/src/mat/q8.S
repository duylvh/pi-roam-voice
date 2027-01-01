// A single signed Q8 GEMM tile. x0 packed input, x1 weights, x2 activation
// scales, x3 weight scales, x4 bias, x5 output, x6 byte stride, x7 K / 32.
.arch armv9-a+sme2
.text
.private_extern _qwen_engine_q8_32
.p2align 5
_qwen_engine_q8_32:
    // A streaming mode change invalidates all SIMD registers. Preserve d8-d15.
    stp d8, d9, [sp,#-64]!
    stp d10, d11, [sp,#16]
    stp d12, d13, [sp,#32]
    stp d14, d15, [sp,#48]
    smstart
    ptrue p0.b
    zero {za}
    mov w12, #0
    mov w13, #4
    mov w14, #8
    mov w15, #12
    // Four 16x16 quadrants: reuse each activation and weight vector twice.
    // The second panel of 16 rows (or columns) follows 16*K bytes later.
    add x8, x0, x7, lsl #9
    add x9, x1, x7, lsl #9
    ptrue pn8.b
.p2align 4
Lq8quad:
    ld1b {z0.b-z3.b}, pn8/z, [x0, #0, mul vl]
    ld1b {z4.b-z7.b}, pn8/z, [x8, #0, mul vl]
    ld1b {z8.b-z11.b}, pn8/z, [x1, #0, mul vl]
    ld1b {z12.b-z15.b}, pn8/z, [x9, #0, mul vl]
    smopa za0.s, p0/m, p0/m, z0.b, z8.b
    smopa za1.s, p0/m, p0/m, z0.b, z12.b
    smopa za2.s, p0/m, p0/m, z4.b, z8.b
    smopa za3.s, p0/m, p0/m, z4.b, z12.b
    smopa za0.s, p0/m, p0/m, z1.b, z9.b
    smopa za1.s, p0/m, p0/m, z1.b, z13.b
    smopa za2.s, p0/m, p0/m, z5.b, z9.b
    smopa za3.s, p0/m, p0/m, z5.b, z13.b
    smopa za0.s, p0/m, p0/m, z2.b, z10.b
    smopa za1.s, p0/m, p0/m, z2.b, z14.b
    smopa za2.s, p0/m, p0/m, z6.b, z10.b
    smopa za3.s, p0/m, p0/m, z6.b, z14.b
    smopa za0.s, p0/m, p0/m, z3.b, z11.b
    smopa za1.s, p0/m, p0/m, z3.b, z15.b
    smopa za2.s, p0/m, p0/m, z7.b, z11.b
    smopa za3.s, p0/m, p0/m, z7.b, z15.b
    ld1b {z16.b-z19.b}, pn8/z, [x0, #4, mul vl]
    ld1b {z20.b-z23.b}, pn8/z, [x8, #4, mul vl]
    ld1b {z24.b-z27.b}, pn8/z, [x1, #4, mul vl]
    ld1b {z28.b-z31.b}, pn8/z, [x9, #4, mul vl]
    smopa za0.s, p0/m, p0/m, z16.b, z24.b
    smopa za1.s, p0/m, p0/m, z16.b, z28.b
    smopa za2.s, p0/m, p0/m, z20.b, z24.b
    smopa za3.s, p0/m, p0/m, z20.b, z28.b
    smopa za0.s, p0/m, p0/m, z17.b, z25.b
    smopa za1.s, p0/m, p0/m, z17.b, z29.b
    smopa za2.s, p0/m, p0/m, z21.b, z25.b
    smopa za3.s, p0/m, p0/m, z21.b, z29.b
    smopa za0.s, p0/m, p0/m, z18.b, z26.b
    smopa za1.s, p0/m, p0/m, z18.b, z30.b
    smopa za2.s, p0/m, p0/m, z22.b, z26.b
    smopa za3.s, p0/m, p0/m, z22.b, z30.b
    smopa za0.s, p0/m, p0/m, z19.b, z27.b
    smopa za1.s, p0/m, p0/m, z19.b, z31.b
    smopa za2.s, p0/m, p0/m, z23.b, z27.b
    smopa za3.s, p0/m, p0/m, z23.b, z31.b
    add x0, x0, #512
    add x8, x8, #512
    add x1, x1, #512
    add x9, x9, #512
    subs x7, x7, #1
    b.ne Lq8quad
// Each destination first scales the signed dot by the per-row input scale,
// then applies the per-column weight scale and bias in one fused operation.
// This is the same order as the NEON kernel, including both roundings.
.macro q8store tile
    ld1w {z6.s}, p0/z, [x3]
    ld1w {z7.s}, p0/z, [x4]
    .irp i,12,13,14,15
    ld1rqw {z0.s}, p0/z, [x2]
    add x2, x2, #16
    mova {z16.s-z19.s}, \tile\()[w\i,0:3]
    scvtf {z16.s-z19.s}, {z16.s-z19.s}
    fmul z16.s, z16.s, z0.s[0]
    fmul z17.s, z17.s, z0.s[1]
    fmul z18.s, z18.s, z0.s[2]
    fmul z19.s, z19.s, z0.s[3]
    fmad z16.s, p0/m, z6.s, z7.s
    st1w {z16.s}, p0, [x5]
    add x5, x5, x6
    fmad z17.s, p0/m, z6.s, z7.s
    st1w {z17.s}, p0, [x5]
    add x5, x5, x6
    fmad z18.s, p0/m, z6.s, z7.s
    st1w {z18.s}, p0, [x5]
    add x5, x5, x6
    fmad z19.s, p0/m, z6.s, z7.s
    st1w {z19.s}, p0, [x5]
    add x5, x5, x6
    .endr
.endm
    mov x10, x5
    q8store za0h.s
    q8store za2h.s
    add x5, x10, #64
    sub x2, x2, #128
    add x3, x3, #64
    add x4, x4, #64
    q8store za1h.s
    q8store za3h.s
    smstop
    ldp d14, d15, [sp,#48]
    ldp d12, d13, [sp,#32]
    ldp d10, d11, [sp,#16]
    ldp d8, d9, [sp],#64
    ret
