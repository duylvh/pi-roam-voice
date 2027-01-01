// Darwin private-ZA leaf from non-streaming Rust. Preserve callee-saved d8-d15.
.arch armv9-a+sme2
.text
.p2align 4
.private_extern _qwen_engine_svl
_qwen_engine_svl:
    rdsvl x0, #1
    ret

.private_extern _qwen_engine_za_free
_qwen_engine_za_free:
    mrs x0, TPIDR2_EL0
    cmp x0, #0
    cset x0, eq
    ret

.private_extern _qwen_engine_q4_16
.p2align 5
_qwen_engine_q4_16:
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart
    ptrue p0.b
    mov w12, #0
    mov w13, #4
    mov w14, #8
    mov w15, #12

// ZA0 stores 256 exact 64-element signed integer dots. ZA1 stores the
// associated multiplier matrix (activation_scale * weight_scale, in FP32).
// Move four rows at a time into SVE. Single rounding, same FMA tree as NEON.
.macro input4
    ld1b {z0.b}, p0/z, [x0]
    ld1b {z1.b}, p0/z, [x8]
    ld1b {z2.b}, p0/z, [x0, #1, mul vl]
    ld1b {z3.b}, p0/z, [x8, #1, mul vl]
    ld1b {z4.b}, p0/z, [x0, #2, mul vl]
    ld1b {z5.b}, p0/z, [x8, #2, mul vl]
    ld1b {z6.b}, p0/z, [x0, #3, mul vl]
    ld1b {z7.b}, p0/z, [x8, #3, mul vl]
    add x0, x0, #256
    add x8, x8, #256
.endm
.macro step acc
    smopa \acc, p0/m, p0/m, z0.b, z1.b
    smopa \acc, p0/m, p0/m, z2.b, z3.b
    smopa \acc, p0/m, p0/m, z4.b, z5.b
    smopa \acc, p0/m, p0/m, z6.b, z7.b
.endm
.macro scales acc
    ld1w {z0.s}, p0/z, [x0]
    ld1w {z1.s}, p0/z, [x9]
    add x0, x0, #64
    add x9, x9, #64
    fmopa \acc, p0/m, p0/m, z0.s, z1.s
.endm
.macro finish dots, sc, index, a, b, c, d
    mova {z8.s-z11.s}, \dots\()[\index,0:3]
    mova {z12.s-z15.s}, \sc\()[\index,0:3]
    scvtf {z8.s-z11.s}, {z8.s-z11.s}
    fmla \a, p0/m, z8.s, z12.s
    fmla \b, p0/m, z9.s, z13.s
    fmla \c, p0/m, z10.s, z14.s
    fmla \d, p0/m, z11.s, z15.s
.endm
.macro overlap acc, dots, sc
    input4
    step \acc
    finish \dots,\sc,w12,z16.s,z17.s,z18.s,z19.s
    input4
    step \acc
    finish \dots,\sc,w13,z20.s,z21.s,z22.s,z23.s
    input4
    step \acc
    finish \dots,\sc,w14,z24.s,z25.s,z26.s,z27.s
    input4
    step \acc
    finish \dots,\sc,w15,z28.s,z29.s,z30.s,z31.s
.endm
Ltile:
    mov x8, x1
    mov x9, x2
    mov x10, x6
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    mov z\i\().s, #0
    .endr
    zero {za}
    .rept 4
    input4
    step za0.s
    .endr
    scales za1.s
Lnext:
    zero {za2.s,za3.s}
    overlap za2.s,za0h.s,za1h.s
    scales za3.s
    subs x10, x10, #2
    b.eq Llast
    zero {za0.s,za1.s}
    overlap za0.s,za2h.s,za3h.s
    scales za1.s
    b Lnext
Llast:
    finish za2h.s,za3h.s,w12,z16.s,z17.s,z18.s,z19.s
    finish za2h.s,za3h.s,w13,z20.s,z21.s,z22.s,z23.s
    finish za2h.s,za3h.s,w14,z24.s,z25.s,z26.s,z27.s
    finish za2h.s,za3h.s,w15,z28.s,z29.s,z30.s,z31.s
    ld1w {z0.s}, p0/z, [x3]
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    fadd z1.s, z\i\().s, z0.s
    st1w {z1.s}, p0, [x4]
    add x4, x4, x5
    subs x7, x7, #1
    b.eq Ldone
    .endr
    b Ltile
Ldone:
    smstop
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
