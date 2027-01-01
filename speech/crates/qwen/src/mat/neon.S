// M=6, N=16, K=64. Three pairs of input rows, eight output pairs.
.arch armv8.6-a+i8mm
.text
.private_extern _qwen_engine_pair
.p2align 5
_qwen_engine_pair:
 stp d8,d9,[sp,#-64]!
 stp d10,d11,[sp,#16]
 stp d12,d13,[sp,#32]
 stp d14,d15,[sp,#48]
.macro dot3 w, a, b, c
 smmla \a, v0.16b, \w
 smmla \b, v1.16b, \w
 smmla \c, v2.16b, \w
.endm
.macro dots offset, ww
 ldr q0,[x1,#(\offset)]
 ldr q1,[x1,#(\offset + 128)]
 ldr q2,[x1,#(\offset + 256)]
 ldp q4,q5,[x0,#(\ww)]
 ldp q6,q7,[x0,#(\ww + 32)]
 dot3 v4.16b,v8.4s,v16.4s,v24.4s
 dot3 v5.16b,v9.4s,v17.4s,v25.4s
 dot3 v6.16b,v10.4s,v18.4s,v26.4s
 dot3 v7.16b,v11.4s,v19.4s,v27.4s
 ldp q4,q5,[x0,#(\ww + 64)]
 ldp q6,q7,[x0,#(\ww + 96)]
 dot3 v4.16b,v12.4s,v20.4s,v28.4s
 dot3 v5.16b,v13.4s,v21.4s,v29.4s
 dot3 v6.16b,v14.4s,v22.4s,v30.4s
 dot3 v7.16b,v15.4s,v23.4s,v31.4s
.endm
.macro accumulate a, b, c, off
 ld1r {v3.2d},[x6],#8
 ldr q4,[x4,#(\off)]
 ldr q5,[x4,#(\off+128)]
 ldr q6,[x4,#(\off+256)]
 scvtf \a,\a
 scvtf \b,\b
 scvtf \c,\c
 fmul v7.4s,v3.4s,v0.4s
 fmla v4.4s,\a,v7.4s
 fmul v7.4s,v3.4s,v1.4s
 fmla v5.4s,\b,v7.4s
 fmul v7.4s,v3.4s,v2.4s
 fmla v6.4s,\c,v7.4s
 str q4,[x4,#(\off)]
 str q5,[x4,#(\off+128)]
 str q6,[x4,#(\off+256)]
.endm
Lrows:
 .irp i,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
 movi v\i\().2d,#0
 .endr
 dots 0,0
 dots 16,128
 dots 32,256
 dots 48,384
 dots 64,512
 dots 80,640
 dots 96,768
 dots 112,896
 mov x6,x2
 ldp q0,q1,[x3]
 ldr q2,[x3,#32]
 accumulate v8.4s,v16.4s,v24.4s,0
 accumulate v9.4s,v17.4s,v25.4s,16
 accumulate v10.4s,v18.4s,v26.4s,32
 accumulate v11.4s,v19.4s,v27.4s,48
 accumulate v12.4s,v20.4s,v28.4s,64
 accumulate v13.4s,v21.4s,v29.4s,80
 accumulate v14.4s,v22.4s,v30.4s,96
 accumulate v15.4s,v23.4s,v31.4s,112
 add x1,x1,#384
 add x3,x3,#48
 add x4,x4,#384
 subs x5,x5,#1
 b.ne Lrows
 ldp d14,d15,[sp,#48]
 ldp d12,d13,[sp,#32]
 ldp d10,d11,[sp,#16]
 ldp d8,d9,[sp],#64
 ret
