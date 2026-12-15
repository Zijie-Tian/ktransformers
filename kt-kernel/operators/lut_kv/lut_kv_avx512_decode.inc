/* Ice Lake-SP AVX-512F/BW/DQ/VL/VBMI/VNNI/FMA/F16C fused decode microkernels. */

#define GQA_TILE_MAX 8

/* Execute TWO 16-channel panels (`2*b` and `2*b+1`) back-to-back for 1 query while
 * keeping the caller's FP32 accumulators register-pinned.
 */
LUT_KV_ALWAYS_INLINE void vnni_pv_pair32_avx512(__m512 *acc_even,
                                                __m512 *acc_odd,
                                                const uint32_t * restrict pa8,
                                                const uint8_t qs_even[4][64],
                                                const uint8_t qs_odd[4][64],
                                                float blk_scale,
                                                __m512i v_s8_lut,
                                                __m512i v_0f) {
    __m512i ia = _mm512_setzero_si512();
    __m512i ib = _mm512_setzero_si512();

    #define STEP_G4_1Q(g) do { \
        __m512i _ze = _mm512_load_si512(qs_even[g]); \
        __m512i _zo = _mm512_load_si512(qs_odd[g]);  \
        __m512i _be_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_ze, v_0f)); \
        __m512i _be_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_ze, 4), v_0f)); \
        __m512i _bo_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_zo, v_0f)); \
        __m512i _bo_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_zo, 4), v_0f)); \
        __m512i _pl = _mm512_set1_epi32((int32_t)pa8[g]); \
        __m512i _ph = _mm512_set1_epi32((int32_t)pa8[(g) + 4]); \
        ia = _mm512_dpbusd_epi32(ia, _pl, _be_lo); \
        ia = _mm512_dpbusd_epi32(ia, _ph, _be_hi); \
        ib = _mm512_dpbusd_epi32(ib, _pl, _bo_lo); \
        ib = _mm512_dpbusd_epi32(ib, _ph, _bo_hi); \
    } while (0)

    STEP_G4_1Q(0);
    STEP_G4_1Q(1);
    STEP_G4_1Q(2);
    STEP_G4_1Q(3);
    #undef STEP_G4_1Q

    __m512 v_sc = _mm512_set1_ps(blk_scale);
    *acc_even = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia), v_sc, *acc_even);
    *acc_odd  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib), v_sc, *acc_odd);
}

/* Shared-V-unpack multi-query VNNI PV leaf microkernels (`noinline` guarantees clean
 * register allocation with zero ZMM spills inside the outer page loop).
 */
LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void vnni_pv_pair32_q4_avx512(float * const * restrict outs_even,
                                     float * const * restrict outs_odd,
                                     const uint32_t * const * restrict pa_ptrs,
                                     const float * restrict blk_scales,
                                     const uint8_t qs_even[4][64],
                                     const uint8_t qs_odd[4][64],
                                     __m512i v_s8_lut,
                                     __m512i v_0f) {
    const uint32_t *p0 = pa_ptrs[0], *p1 = pa_ptrs[1], *p2 = pa_ptrs[2], *p3 = pa_ptrs[3];
    __m512i ia0 = _mm512_setzero_si512(), ib0 = _mm512_setzero_si512();
    __m512i ia1 = _mm512_setzero_si512(), ib1 = _mm512_setzero_si512();
    __m512i ia2 = _mm512_setzero_si512(), ib2 = _mm512_setzero_si512();
    __m512i ia3 = _mm512_setzero_si512(), ib3 = _mm512_setzero_si512();

    #define STEP_G4_Q4(g) do { \
        __m512i _ze = _mm512_load_si512(qs_even[g]); \
        __m512i _zo = _mm512_load_si512(qs_odd[g]);  \
        __m512i _be_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_ze, v_0f)); \
        __m512i _be_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_ze, 4), v_0f)); \
        __m512i _bo_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_zo, v_0f)); \
        __m512i _bo_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_zo, 4), v_0f)); \
        __m512i _p0l = _mm512_set1_epi32((int32_t)p0[g]),     _p0h = _mm512_set1_epi32((int32_t)p0[(g) + 4]); \
        ia0 = _mm512_dpbusd_epi32(ia0, _p0l, _be_lo); ia0 = _mm512_dpbusd_epi32(ia0, _p0h, _be_hi); \
        ib0 = _mm512_dpbusd_epi32(ib0, _p0l, _bo_lo); ib0 = _mm512_dpbusd_epi32(ib0, _p0h, _bo_hi); \
        __m512i _p1l = _mm512_set1_epi32((int32_t)p1[g]),     _p1h = _mm512_set1_epi32((int32_t)p1[(g) + 4]); \
        ia1 = _mm512_dpbusd_epi32(ia1, _p1l, _be_lo); ia1 = _mm512_dpbusd_epi32(ia1, _p1h, _be_hi); \
        ib1 = _mm512_dpbusd_epi32(ib1, _p1l, _bo_lo); ib1 = _mm512_dpbusd_epi32(ib1, _p1h, _bo_hi); \
        __m512i _p2l = _mm512_set1_epi32((int32_t)p2[g]),     _p2h = _mm512_set1_epi32((int32_t)p2[(g) + 4]); \
        ia2 = _mm512_dpbusd_epi32(ia2, _p2l, _be_lo); ia2 = _mm512_dpbusd_epi32(ia2, _p2h, _be_hi); \
        ib2 = _mm512_dpbusd_epi32(ib2, _p2l, _bo_lo); ib2 = _mm512_dpbusd_epi32(ib2, _p2h, _bo_hi); \
        __m512i _p3l = _mm512_set1_epi32((int32_t)p3[g]),     _p3h = _mm512_set1_epi32((int32_t)p3[(g) + 4]); \
        ia3 = _mm512_dpbusd_epi32(ia3, _p3l, _be_lo); ia3 = _mm512_dpbusd_epi32(ia3, _p3h, _be_hi); \
        ib3 = _mm512_dpbusd_epi32(ib3, _p3l, _bo_lo); ib3 = _mm512_dpbusd_epi32(ib3, _p3h, _bo_hi); \
    } while (0)

    STEP_G4_Q4(0);
    STEP_G4_Q4(1);
    STEP_G4_Q4(2);
    STEP_G4_Q4(3);
    #undef STEP_G4_Q4

    __m512 s0 = _mm512_set1_ps(blk_scales[0]);
    _mm512_store_ps(outs_even[0], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia0), s0, _mm512_load_ps(outs_even[0])));
    _mm512_store_ps(outs_odd[0],  _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib0), s0, _mm512_load_ps(outs_odd[0])));
    __m512 s1 = _mm512_set1_ps(blk_scales[1]);
    _mm512_store_ps(outs_even[1], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia1), s1, _mm512_load_ps(outs_even[1])));
    _mm512_store_ps(outs_odd[1],  _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib1), s1, _mm512_load_ps(outs_odd[1])));
    __m512 s2 = _mm512_set1_ps(blk_scales[2]);
    _mm512_store_ps(outs_even[2], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia2), s2, _mm512_load_ps(outs_even[2])));
    _mm512_store_ps(outs_odd[2],  _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib2), s2, _mm512_load_ps(outs_odd[2])));
    __m512 s3 = _mm512_set1_ps(blk_scales[3]);
    _mm512_store_ps(outs_even[3], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia3), s3, _mm512_load_ps(outs_even[3])));
    _mm512_store_ps(outs_odd[3],  _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib3), s3, _mm512_load_ps(outs_odd[3])));
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void vnni_pv_pair32_q3_avx512(float * const * restrict outs_even,
                                     float * const * restrict outs_odd,
                                     const uint32_t * const * restrict pa_ptrs,
                                     const float * restrict blk_scales,
                                     const uint8_t qs_even[4][64],
                                     const uint8_t qs_odd[4][64],
                                     __m512i v_s8_lut,
                                     __m512i v_0f) {
    const uint32_t *p0 = pa_ptrs[0], *p1 = pa_ptrs[1], *p2 = pa_ptrs[2];
    __m512i ia0 = _mm512_setzero_si512(), ib0 = _mm512_setzero_si512();
    __m512i ia1 = _mm512_setzero_si512(), ib1 = _mm512_setzero_si512();
    __m512i ia2 = _mm512_setzero_si512(), ib2 = _mm512_setzero_si512();

    #define STEP_G4_Q3(g) do { \
        __m512i _ze = _mm512_load_si512(qs_even[g]); \
        __m512i _zo = _mm512_load_si512(qs_odd[g]);  \
        __m512i _be_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_ze, v_0f)); \
        __m512i _be_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_ze, 4), v_0f)); \
        __m512i _bo_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_zo, v_0f)); \
        __m512i _bo_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_zo, 4), v_0f)); \
        __m512i _p0l = _mm512_set1_epi32((int32_t)p0[g]),     _p0h = _mm512_set1_epi32((int32_t)p0[(g) + 4]); \
        ia0 = _mm512_dpbusd_epi32(ia0, _p0l, _be_lo); ia0 = _mm512_dpbusd_epi32(ia0, _p0h, _be_hi); \
        ib0 = _mm512_dpbusd_epi32(ib0, _p0l, _bo_lo); ib0 = _mm512_dpbusd_epi32(ib0, _p0h, _bo_hi); \
        __m512i _p1l = _mm512_set1_epi32((int32_t)p1[g]),     _p1h = _mm512_set1_epi32((int32_t)p1[(g) + 4]); \
        ia1 = _mm512_dpbusd_epi32(ia1, _p1l, _be_lo); ia1 = _mm512_dpbusd_epi32(ia1, _p1h, _be_hi); \
        ib1 = _mm512_dpbusd_epi32(ib1, _p1l, _bo_lo); ib1 = _mm512_dpbusd_epi32(ib1, _p1h, _bo_hi); \
        __m512i _p2l = _mm512_set1_epi32((int32_t)p2[g]),     _p2h = _mm512_set1_epi32((int32_t)p2[(g) + 4]); \
        ia2 = _mm512_dpbusd_epi32(ia2, _p2l, _be_lo); ia2 = _mm512_dpbusd_epi32(ia2, _p2h, _be_hi); \
        ib2 = _mm512_dpbusd_epi32(ib2, _p2l, _bo_lo); ib2 = _mm512_dpbusd_epi32(ib2, _p2h, _bo_hi); \
    } while (0)

    STEP_G4_Q3(0);
    STEP_G4_Q3(1);
    STEP_G4_Q3(2);
    STEP_G4_Q3(3);
    #undef STEP_G4_Q3

    __m512 s0 = _mm512_set1_ps(blk_scales[0]);
    _mm512_store_ps(outs_even[0], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia0), s0, _mm512_load_ps(outs_even[0])));
    _mm512_store_ps(outs_odd[0],  _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib0), s0, _mm512_load_ps(outs_odd[0])));
    __m512 s1 = _mm512_set1_ps(blk_scales[1]);
    _mm512_store_ps(outs_even[1], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia1), s1, _mm512_load_ps(outs_even[1])));
    _mm512_store_ps(outs_odd[1],  _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib1), s1, _mm512_load_ps(outs_odd[1])));
    __m512 s2 = _mm512_set1_ps(blk_scales[2]);
    _mm512_store_ps(outs_even[2], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia2), s2, _mm512_load_ps(outs_even[2])));
    _mm512_store_ps(outs_odd[2],  _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib2), s2, _mm512_load_ps(outs_odd[2])));
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void vnni_pv_pair32_q2_avx512(float * const * restrict outs_even,
                                     float * const * restrict outs_odd,
                                     const uint32_t * const * restrict pa_ptrs,
                                     const float * restrict blk_scales,
                                     const uint8_t qs_even[4][64],
                                     const uint8_t qs_odd[4][64],
                                     __m512i v_s8_lut,
                                     __m512i v_0f) {
    const uint32_t *p0 = pa_ptrs[0], *p1 = pa_ptrs[1];
    __m512i ia0 = _mm512_setzero_si512(), ib0 = _mm512_setzero_si512();
    __m512i ia1 = _mm512_setzero_si512(), ib1 = _mm512_setzero_si512();

    #define STEP_G4_Q2(g) do { \
        __m512i _ze = _mm512_load_si512(qs_even[g]); \
        __m512i _zo = _mm512_load_si512(qs_odd[g]);  \
        __m512i _be_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_ze, v_0f)); \
        __m512i _be_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_ze, 4), v_0f)); \
        __m512i _bo_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_zo, v_0f)); \
        __m512i _bo_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_zo, 4), v_0f)); \
        __m512i _p0l = _mm512_set1_epi32((int32_t)p0[g]),     _p0h = _mm512_set1_epi32((int32_t)p0[(g) + 4]); \
        ia0 = _mm512_dpbusd_epi32(ia0, _p0l, _be_lo); ia0 = _mm512_dpbusd_epi32(ia0, _p0h, _be_hi); \
        ib0 = _mm512_dpbusd_epi32(ib0, _p0l, _bo_lo); ib0 = _mm512_dpbusd_epi32(ib0, _p0h, _bo_hi); \
        __m512i _p1l = _mm512_set1_epi32((int32_t)p1[g]),     _p1h = _mm512_set1_epi32((int32_t)p1[(g) + 4]); \
        ia1 = _mm512_dpbusd_epi32(ia1, _p1l, _be_lo); ia1 = _mm512_dpbusd_epi32(ia1, _p1h, _be_hi); \
        ib1 = _mm512_dpbusd_epi32(ib1, _p1l, _bo_lo); ib1 = _mm512_dpbusd_epi32(ib1, _p1h, _bo_hi); \
    } while (0)

    STEP_G4_Q2(0);
    STEP_G4_Q2(1);
    STEP_G4_Q2(2);
    STEP_G4_Q2(3);
    #undef STEP_G4_Q2

    __m512 s0 = _mm512_set1_ps(blk_scales[0]);
    _mm512_store_ps(outs_even[0], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia0), s0, _mm512_load_ps(outs_even[0])));
    _mm512_store_ps(outs_odd[0],  _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib0), s0, _mm512_load_ps(outs_odd[0])));
    __m512 s1 = _mm512_set1_ps(blk_scales[1]);
    _mm512_store_ps(outs_even[1], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia1), s1, _mm512_load_ps(outs_even[1])));
    _mm512_store_ps(outs_odd[1],  _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib1), s1, _mm512_load_ps(outs_odd[1])));
}

/* Register-pinned 8-query shared-V panel (8 ZMM accumulators, zero spills!). */
LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void vnni_pv_panel16_q8_avx512(float * const * restrict outs,
                                      const uint32_t * const * restrict pa_ptrs,
                                      const float * restrict blk_scales,
                                      const uint8_t qs[4][64],
                                      __m512i v_s8_lut,
                                      __m512i v_0f) {
    const uint32_t *p0 = pa_ptrs[0], *p1 = pa_ptrs[1], *p2 = pa_ptrs[2], *p3 = pa_ptrs[3];
    const uint32_t *p4 = pa_ptrs[4], *p5 = pa_ptrs[5], *p6 = pa_ptrs[6], *p7 = pa_ptrs[7];
    __m512i i0 = _mm512_setzero_si512(), i1 = _mm512_setzero_si512();
    __m512i i2 = _mm512_setzero_si512(), i3 = _mm512_setzero_si512();
    __m512i i4 = _mm512_setzero_si512(), i5 = _mm512_setzero_si512();
    __m512i i6 = _mm512_setzero_si512(), i7 = _mm512_setzero_si512();

    #define STEP_P16_Q8(g) do { \
        __m512i _z  = _mm512_load_si512(qs[g]); \
        __m512i _bl = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_z, v_0f)); \
        __m512i _bh = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_z, 4), v_0f)); \
        i0 = _mm512_dpbusd_epi32(i0, _mm512_set1_epi32((int32_t)p0[g]), _bl); \
        i0 = _mm512_dpbusd_epi32(i0, _mm512_set1_epi32((int32_t)p0[(g)+4]), _bh); \
        i1 = _mm512_dpbusd_epi32(i1, _mm512_set1_epi32((int32_t)p1[g]), _bl); \
        i1 = _mm512_dpbusd_epi32(i1, _mm512_set1_epi32((int32_t)p1[(g)+4]), _bh); \
        i2 = _mm512_dpbusd_epi32(i2, _mm512_set1_epi32((int32_t)p2[g]), _bl); \
        i2 = _mm512_dpbusd_epi32(i2, _mm512_set1_epi32((int32_t)p2[(g)+4]), _bh); \
        i3 = _mm512_dpbusd_epi32(i3, _mm512_set1_epi32((int32_t)p3[g]), _bl); \
        i3 = _mm512_dpbusd_epi32(i3, _mm512_set1_epi32((int32_t)p3[(g)+4]), _bh); \
        i4 = _mm512_dpbusd_epi32(i4, _mm512_set1_epi32((int32_t)p4[g]), _bl); \
        i4 = _mm512_dpbusd_epi32(i4, _mm512_set1_epi32((int32_t)p4[(g)+4]), _bh); \
        i5 = _mm512_dpbusd_epi32(i5, _mm512_set1_epi32((int32_t)p5[g]), _bl); \
        i5 = _mm512_dpbusd_epi32(i5, _mm512_set1_epi32((int32_t)p5[(g)+4]), _bh); \
        i6 = _mm512_dpbusd_epi32(i6, _mm512_set1_epi32((int32_t)p6[g]), _bl); \
        i6 = _mm512_dpbusd_epi32(i6, _mm512_set1_epi32((int32_t)p6[(g)+4]), _bh); \
        i7 = _mm512_dpbusd_epi32(i7, _mm512_set1_epi32((int32_t)p7[g]), _bl); \
        i7 = _mm512_dpbusd_epi32(i7, _mm512_set1_epi32((int32_t)p7[(g)+4]), _bh); \
    } while (0)

    STEP_P16_Q8(0);
    STEP_P16_Q8(1);
    STEP_P16_Q8(2);
    STEP_P16_Q8(3);
    #undef STEP_P16_Q8

    _mm512_store_ps(outs[0], _mm512_fmadd_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(blk_scales[0]), _mm512_load_ps(outs[0])));
    _mm512_store_ps(outs[1], _mm512_fmadd_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(blk_scales[1]), _mm512_load_ps(outs[1])));
    _mm512_store_ps(outs[2], _mm512_fmadd_ps(_mm512_cvtepi32_ps(i2), _mm512_set1_ps(blk_scales[2]), _mm512_load_ps(outs[2])));
    _mm512_store_ps(outs[3], _mm512_fmadd_ps(_mm512_cvtepi32_ps(i3), _mm512_set1_ps(blk_scales[3]), _mm512_load_ps(outs[3])));
    _mm512_store_ps(outs[4], _mm512_fmadd_ps(_mm512_cvtepi32_ps(i4), _mm512_set1_ps(blk_scales[4]), _mm512_load_ps(outs[4])));
    _mm512_store_ps(outs[5], _mm512_fmadd_ps(_mm512_cvtepi32_ps(i5), _mm512_set1_ps(blk_scales[5]), _mm512_load_ps(outs[5])));
    _mm512_store_ps(outs[6], _mm512_fmadd_ps(_mm512_cvtepi32_ps(i6), _mm512_set1_ps(blk_scales[6]), _mm512_load_ps(outs[6])));
    _mm512_store_ps(outs[7], _mm512_fmadd_ps(_mm512_cvtepi32_ps(i7), _mm512_set1_ps(blk_scales[7]), _mm512_load_ps(outs[7])));
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void vnni_pv_panel16_manyq_avx512(float * const * restrict outs,
                                         const uint32_t * const * restrict pa_ptrs,
                                         const float * restrict blk_scales,
                                         int nb,
                                         const uint8_t qs[4][64],
                                         __m512i v_s8_lut,
                                         __m512i v_0f) {
    __m512i ia[GQA_TILE_MAX];
    for (int qi = 0; qi < nb; ++qi) ia[qi] = _mm512_setzero_si512();
    for (int g = 0; g < 4; ++g) {
        __m512i z    = _mm512_load_si512(qs[g]);
        __m512i b_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(z, v_0f));
        __m512i b_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(z, 4), v_0f));
        for (int qi = 0; qi < nb; ++qi) {
            __m512i pl = _mm512_set1_epi32((int32_t)pa_ptrs[qi][g]);
            __m512i ph = _mm512_set1_epi32((int32_t)pa_ptrs[qi][g + 4]);
            ia[qi] = _mm512_dpbusd_epi32(ia[qi], pl, b_lo);
            ia[qi] = _mm512_dpbusd_epi32(ia[qi], ph, b_hi);
        }
    }
    for (int qi = 0; qi < nb; ++qi) {
        __m512 sc = _mm512_set1_ps(blk_scales[qi]);
        _mm512_store_ps(outs[qi], _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia[qi]), sc, _mm512_load_ps(outs[qi])));
    }
}

LUT_KV_ALWAYS_INLINE void vnni_pv_pair32_multiq_avx512(float * const * restrict outs_even,
                                                       float * const * restrict outs_odd,
                                                       const uint32_t * const * restrict pa_ptrs,
                                                       const float * restrict blk_scales,
                                                       int nb,
                                                       const uint8_t qs_even[4][64],
                                                       const uint8_t qs_odd[4][64],
                                                       __m512i v_s8_lut,
                                                       __m512i v_0f) {
    if (nb == 4) {
        vnni_pv_pair32_q4_avx512(outs_even, outs_odd, pa_ptrs, blk_scales, qs_even, qs_odd, v_s8_lut, v_0f);
    } else if (nb == 8) {
        vnni_pv_panel16_q8_avx512(outs_even, pa_ptrs, blk_scales, qs_even, v_s8_lut, v_0f);
        vnni_pv_panel16_q8_avx512(outs_odd,  pa_ptrs, blk_scales, qs_odd,  v_s8_lut, v_0f);
    } else if (nb == 3) {
        vnni_pv_pair32_q3_avx512(outs_even, outs_odd, pa_ptrs, blk_scales, qs_even, qs_odd, v_s8_lut, v_0f);
    } else if (nb == 2) {
        vnni_pv_pair32_q2_avx512(outs_even, outs_odd, pa_ptrs, blk_scales, qs_even, qs_odd, v_s8_lut, v_0f);
    } else if (nb == 1) {
        __m512 fe = _mm512_load_ps(outs_even[0]);
        __m512 fo = _mm512_load_ps(outs_odd[0]);
        vnni_pv_pair32_avx512(&fe, &fo, pa_ptrs[0], qs_even, qs_odd, blk_scales[0], v_s8_lut, v_0f);
        _mm512_store_ps(outs_even[0], fe);
        _mm512_store_ps(outs_odd[0],  fo);
    } else {
        vnni_pv_panel16_manyq_avx512(outs_even, pa_ptrs, blk_scales, nb, qs_even, v_s8_lut, v_0f);
        vnni_pv_panel16_manyq_avx512(outs_odd,  pa_ptrs, blk_scales, nb, qs_odd,  v_s8_lut, v_0f);
    }
}

/* Zero-Port-5 128-bit horizontal max using PHMINPOSUW on (x ^ 0x7FFF). */
LUT_KV_ALWAYS_INLINE int16_t hmax_epi16_512(__m512i v) {
    __m256i m256 = _mm256_max_epi16(_mm512_castsi512_si256(v),
                                    _mm512_extracti64x4_epi64(v, 1));
    __m128i m128 = _mm_max_epi16(_mm256_castsi256_si128(m256),
                                 _mm256_extracti128_si256(m256, 1));
    __m128i inv  = _mm_xor_si128(m128, _mm_set1_epi16(0x7FFF));
    __m128i mp   = _mm_minpos_epu16(inv);
    return (int16_t)((_mm_cvtsi128_si32(mp) & 0xFFFF) ^ 0x7FFF);
}

LUT_KV_ALWAYS_INLINE __m512i pack_f32x32_to_s16_idx28_avx512(__m512 f_lo, __m512 f_hi) {
    const __m512 vmin = _mm512_set1_ps(-32767.0f);
    const __m512 vmax = _mm512_set1_ps( 32767.0f);
    __m256i s0 = _mm512_cvtsepi32_epi16(_mm512_cvt_roundps_epi32(
        _mm512_max_ps(vmin, _mm512_min_ps(vmax, f_lo)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    __m256i s1 = _mm512_cvtsepi32_epi16(_mm512_cvt_roundps_epi32(
        _mm512_max_ps(vmin, _mm512_min_ps(vmax, f_hi)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    return _mm512_inserti64x4(_mm512_castsi256_si512(s0), s1, 1);
}

LUT_KV_ALWAYS_INLINE __m512i qk_rne_avx512(__m512i x, int f) {
    const __m128i shift = _mm_cvtsi32_si128(f);
    __m512i odd = _mm512_and_si512(_mm512_sra_epi32(x, shift), _mm512_set1_epi32(1));
    __m512i bias = _mm512_add_epi32(odd, _mm512_set1_epi32((1 << (f - 1)) - 1));
    return _mm512_sra_epi32(_mm512_add_epi32(x, bias), shift);
}

LUT_KV_ALWAYS_INLINE void fold_qk_i32_avx512(__m512i acc[2], __m512i sum, __m512i h,
                                             const prepared_q_t *pq, int b) {
    __m512i m = _mm512_mulhrs_epi16(h, _mm512_set1_epi16(pq->qk_i32_w[b]));
    __m512i z = _mm512_sub_epi16(sum, _mm512_set1_epi16(1008));
    /* VPDPWSSD adds adjacent products. Mask one word in each pair so each
     * dword still represents just one token. Interleave only at the exit. */
    __m512i even = _mm512_dpwssd_epi32(b ? acc[0] : _mm512_setzero_si512(), z,
                                      _mm512_and_si512(m, _mm512_set1_epi32(0xffff)));
    __m512i odd = _mm512_dpwssd_epi32(b ? acc[1] : _mm512_setzero_si512(), z,
                                     _mm512_and_si512(m, _mm512_set1_epi32(-65536)));
    acc[0] = even;
    acc[1] = odd;
}

LUT_KV_ALWAYS_INLINE __m512i finish_qk_i32_avx512(const __m512i acc[2], int f) {
    __m512i s = _mm512_packs_epi32(qk_rne_avx512(acc[0], f), qk_rne_avx512(acc[1], f));
    const __m512i order = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
    return _mm512_shuffle_epi8(_mm512_max_epi16(s, _mm512_set1_epi16(-32767)), order);
}

/* 1Q VBMI `vpermb` scorer: loads 4 x 16B LUTs per 64B `vmovdqa64` (0 `vbroadcasti32x4`!). */
LUT_KV_ALWAYS_INLINE void score_k_page64_1q_idx28_avx512(const prepared_q_t * restrict pq,
                                                         const lut_k_page64_t * restrict kp,
                                                         __m512i *sub0_i16,
                                                         __m512i *sub1_i16) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    const __m512i v_10   = _mm512_set1_epi8(0x10);
    const __m512i v_20   = _mm512_set1_epi8(0x20);
    const __m512i v_30   = _mm512_set1_epi8(0x30);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    const __m512i v_bias = _mm512_set1_epi16(1008);
    const int fixed      = pq->qk_i32_shift != 0;

    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
    __m512 f2 = _mm512_setzero_ps(), f3 = _mm512_setzero_ps();
    __m512i i_buf[4];

    for (int b = 0; b < 4; ++b) {
        __m512i acc_lo = _mm512_setzero_si512();
        __m512i acc_hi = _mm512_setzero_si512();

        #pragma GCC unroll 1
        for (int k = 0; k < 4; ++k) {
            __m512i zlut   = _mm512_load_si512((const __m512i *)pq->lut_u8[b][4 * k]);
            __m512i pk_a   = _mm512_load_si512(kp->codes[b][2 * k + 0]);
            __m512i pk_b   = _mm512_load_si512(kp->codes[b][2 * k + 1]);

            __m512i idx0_a = _mm512_and_si512(pk_a, v_0f);
            __m512i idx1_a = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_a, 4), v_0f, v_10, 0xEA);
            __m512i idx0_b = _mm512_ternarylogic_epi32(pk_b, v_0f, v_20, 0xEA);
            __m512i idx1_b = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_b, 4), v_0f, v_30, 0xEA);

            __m512i u_a = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, zlut),
                                          _mm512_permutexvar_epi8(idx1_a, zlut));
            acc_lo = _mm512_add_epi16(acc_lo, _mm512_and_si512(u_a, v_00ff));
            acc_hi = _mm512_add_epi16(acc_hi, _mm512_srli_epi16(u_a, 8));

            __m512i u_b = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, zlut),
                                          _mm512_permutexvar_epi8(idx1_b, zlut));
            acc_lo = _mm512_add_epi16(acc_lo, _mm512_and_si512(u_b, v_00ff));
            acc_hi = _mm512_add_epi16(acc_hi, _mm512_srli_epi16(u_b, 8));
        }

        if (fixed) {
            __m512i h_lo = _mm512_load_si512(kp->fixed_scales[b]);
            __m512i h_hi = _mm512_load_si512(kp->fixed_scales[b] + 32);
            fold_qk_i32_avx512(i_buf,     acc_lo, h_lo, pq, b);
            fold_qk_i32_avx512(i_buf + 2, acc_hi, h_hi, pq, b);
            continue;
        }

        __m512i s_lo16 = _mm512_sub_epi16(acc_lo, v_bias);
        __m512i s_hi16 = _mm512_sub_epi16(acc_hi, v_bias);

        __m512 v_ls = _mm512_set1_ps(pq->lut_scale_idx28[b]);
        __m512 hs0 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0))));
        __m512 hs1 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16))));
        __m512 hs2 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32))));
        __m512 hs3 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48))));

        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s_lo16))),      hs0, f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s_lo16, 1))), hs1, f1);
        f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s_hi16))),      hs2, f2);
        f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s_hi16, 1))), hs3, f3);
    }

    if (fixed) {
        *sub0_i16 = finish_qk_i32_avx512(i_buf,     pq->qk_i32_shift);
        *sub1_i16 = finish_qk_i32_avx512(i_buf + 2, pq->qk_i32_shift);
        return;
    }
    *sub0_i16 = pack_f32x32_to_s16_idx28_avx512(f0, f1);
    *sub1_i16 = pack_f32x32_to_s16_idx28_avx512(f2, f3);
}

/* 2Q VBMI `vpermb` leaf scorer (0 ZMM spills). */
LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void score_k_page64_2q_idx28_avx512(const prepared_q_t * restrict pq2,
                                           const lut_k_page64_t * restrict kp,
                                           int16_t s_out[][64]) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    const __m512i v_10   = _mm512_set1_epi8(0x10);
    const __m512i v_20   = _mm512_set1_epi8(0x20);
    const __m512i v_30   = _mm512_set1_epi8(0x30);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    const __m512i v_bias = _mm512_set1_epi16(1008);
    const int fixed      = pq2[0].qk_i32_shift != 0;

    __m512 f0_0 = _mm512_setzero_ps(), f0_1 = _mm512_setzero_ps();
    __m512 f0_2 = _mm512_setzero_ps(), f0_3 = _mm512_setzero_ps();
    __m512 f1_0 = _mm512_setzero_ps(), f1_1 = _mm512_setzero_ps();
    __m512 f1_2 = _mm512_setzero_ps(), f1_3 = _mm512_setzero_ps();
    __m512i i_buf[2][4];

    for (int b = 0; b < 4; ++b) {
        __m512i acc0_lo = _mm512_setzero_si512(), acc0_hi = _mm512_setzero_si512();
        __m512i acc1_lo = _mm512_setzero_si512(), acc1_hi = _mm512_setzero_si512();

        #pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            __m512i pk_a   = _mm512_load_si512(kp->codes[b][2 * k + 0]);
            __m512i pk_b   = _mm512_load_si512(kp->codes[b][2 * k + 1]);
            __m512i idx0_a = _mm512_and_si512(pk_a, v_0f);
            __m512i idx1_a = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_a, 4), v_0f, v_10, 0xEA);
            __m512i idx0_b = _mm512_ternarylogic_epi32(pk_b, v_0f, v_20, 0xEA);
            __m512i idx1_b = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_b, 4), v_0f, v_30, 0xEA);

            __m512i z0 = _mm512_load_si512((const __m512i *)pq2[0].lut_u8[b][4 * k]);
            __m512i u0a = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, z0), _mm512_permutexvar_epi8(idx1_a, z0));
            __m512i u0b = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, z0), _mm512_permutexvar_epi8(idx1_b, z0));
            acc0_lo = _mm512_add_epi16(acc0_lo, _mm512_and_si512(u0a, v_00ff));
            acc0_hi = _mm512_add_epi16(acc0_hi, _mm512_srli_epi16(u0a, 8));
            acc0_lo = _mm512_add_epi16(acc0_lo, _mm512_and_si512(u0b, v_00ff));
            acc0_hi = _mm512_add_epi16(acc0_hi, _mm512_srli_epi16(u0b, 8));

            __m512i z1 = _mm512_load_si512((const __m512i *)pq2[1].lut_u8[b][4 * k]);
            __m512i u1a = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, z1), _mm512_permutexvar_epi8(idx1_a, z1));
            __m512i u1b = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, z1), _mm512_permutexvar_epi8(idx1_b, z1));
            acc1_lo = _mm512_add_epi16(acc1_lo, _mm512_and_si512(u1a, v_00ff));
            acc1_hi = _mm512_add_epi16(acc1_hi, _mm512_srli_epi16(u1a, 8));
            acc1_lo = _mm512_add_epi16(acc1_lo, _mm512_and_si512(u1b, v_00ff));
            acc1_hi = _mm512_add_epi16(acc1_hi, _mm512_srli_epi16(u1b, 8));
        }

        if (fixed) {
            __m512i h_lo = _mm512_load_si512(kp->fixed_scales[b]);
            __m512i h_hi = _mm512_load_si512(kp->fixed_scales[b] + 32);
            fold_qk_i32_avx512(i_buf[0],     acc0_lo, h_lo, pq2 + 0, b);
            fold_qk_i32_avx512(i_buf[0] + 2, acc0_hi, h_hi, pq2 + 0, b);
            fold_qk_i32_avx512(i_buf[1],     acc1_lo, h_lo, pq2 + 1, b);
            fold_qk_i32_avx512(i_buf[1] + 2, acc1_hi, h_hi, pq2 + 1, b);
            continue;
        }

        __m512 h0 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0)));
        __m512 h1 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16)));
        __m512 h2 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32)));
        __m512 h3 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48)));

        __m512i s0_lo = _mm512_sub_epi16(acc0_lo, v_bias), s0_hi = _mm512_sub_epi16(acc0_hi, v_bias);
        __m512 ls0 = _mm512_set1_ps(pq2[0].lut_scale_idx28[b]);
        f0_0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s0_lo))),      _mm512_mul_ps(ls0, h0), f0_0);
        f0_1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s0_lo, 1))), _mm512_mul_ps(ls0, h1), f0_1);
        f0_2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s0_hi))),      _mm512_mul_ps(ls0, h2), f0_2);
        f0_3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s0_hi, 1))), _mm512_mul_ps(ls0, h3), f0_3);

        __m512i s1_lo = _mm512_sub_epi16(acc1_lo, v_bias), s1_hi = _mm512_sub_epi16(acc1_hi, v_bias);
        __m512 ls1 = _mm512_set1_ps(pq2[1].lut_scale_idx28[b]);
        f1_0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s1_lo))),      _mm512_mul_ps(ls1, h0), f1_0);
        f1_1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s1_lo, 1))), _mm512_mul_ps(ls1, h1), f1_1);
        f1_2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s1_hi))),      _mm512_mul_ps(ls1, h2), f1_2);
        f1_3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s1_hi, 1))), _mm512_mul_ps(ls1, h3), f1_3);
    }

    if (fixed) {
        for (int q = 0; q < 2; ++q) {
            _mm512_store_si512((__m512i *)(s_out[q] +  0), finish_qk_i32_avx512(i_buf[q],     pq2[q].qk_i32_shift));
            _mm512_store_si512((__m512i *)(s_out[q] + 32), finish_qk_i32_avx512(i_buf[q] + 2, pq2[q].qk_i32_shift));
        }
        return;
    }
    _mm512_store_si512((__m512i *)(s_out[0] +  0), pack_f32x32_to_s16_idx28_avx512(f0_0, f0_1));
    _mm512_store_si512((__m512i *)(s_out[0] + 32), pack_f32x32_to_s16_idx28_avx512(f0_2, f0_3));
    _mm512_store_si512((__m512i *)(s_out[1] +  0), pack_f32x32_to_s16_idx28_avx512(f1_0, f1_1));
    _mm512_store_si512((__m512i *)(s_out[1] + 32), pack_f32x32_to_s16_idx28_avx512(f1_2, f1_3));
}

/* 3Q VBMI `vpermb` leaf scorer (dedicated for Llama-3.2-3B GQA=3, 0 ZMM spills in k loop!). */
LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void score_k_page64_3q_idx28_avx512(const prepared_q_t * restrict pq3,
                                           const lut_k_page64_t * restrict kp,
                                           int16_t s_out[][64]) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    const __m512i v_10   = _mm512_set1_epi8(0x10);
    const __m512i v_20   = _mm512_set1_epi8(0x20);
    const __m512i v_30   = _mm512_set1_epi8(0x30);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    const __m512i v_bias = _mm512_set1_epi16(1008);
    const int fixed      = pq3[0].qk_i32_shift != 0;

    float f_buf[3][64] __attribute__((aligned(64)));
    __m512i i_buf[3][4];

    for (int b = 0; b < 4; ++b) {
        __m512i acc0_lo = _mm512_setzero_si512(), acc0_hi = _mm512_setzero_si512();
        __m512i acc1_lo = _mm512_setzero_si512(), acc1_hi = _mm512_setzero_si512();
        __m512i acc2_lo = _mm512_setzero_si512(), acc2_hi = _mm512_setzero_si512();

        #pragma GCC unroll 1
        for (int k = 0; k < 4; ++k) {
            __m512i pk_a   = _mm512_load_si512(kp->codes[b][2 * k + 0]);
            __m512i pk_b   = _mm512_load_si512(kp->codes[b][2 * k + 1]);
            __m512i idx0_a = _mm512_and_si512(pk_a, v_0f);
            __m512i idx1_a = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_a, 4), v_0f, v_10, 0xEA);
            __m512i idx0_b = _mm512_ternarylogic_epi32(pk_b, v_0f, v_20, 0xEA);
            __m512i idx1_b = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_b, 4), v_0f, v_30, 0xEA);

            #define ACC_Q3_VPERMB(qi, alo, ahi) do { \
                __m512i _z  = _mm512_load_si512((const __m512i *)pq3[qi].lut_u8[b][4 * k]); \
                __m512i _ua = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, _z), _mm512_permutexvar_epi8(idx1_a, _z)); \
                __m512i _ub = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, _z), _mm512_permutexvar_epi8(idx1_b, _z)); \
                (alo) = _mm512_add_epi16((alo), _mm512_and_si512(_ua, v_00ff)); \
                (ahi) = _mm512_add_epi16((ahi), _mm512_srli_epi16(_ua, 8)); \
                (alo) = _mm512_add_epi16((alo), _mm512_and_si512(_ub, v_00ff)); \
                (ahi) = _mm512_add_epi16((ahi), _mm512_srli_epi16(_ub, 8)); \
            } while (0)

            ACC_Q3_VPERMB(0, acc0_lo, acc0_hi);
            ACC_Q3_VPERMB(1, acc1_lo, acc1_hi);
            ACC_Q3_VPERMB(2, acc2_lo, acc2_hi);
            #undef ACC_Q3_VPERMB
        }

        if (fixed) {
            __m512i h_lo = _mm512_load_si512(kp->fixed_scales[b]);
            __m512i h_hi = _mm512_load_si512(kp->fixed_scales[b] + 32);
            fold_qk_i32_avx512(i_buf[0],     acc0_lo, h_lo, pq3 + 0, b);
            fold_qk_i32_avx512(i_buf[0] + 2, acc0_hi, h_hi, pq3 + 0, b);
            fold_qk_i32_avx512(i_buf[1],     acc1_lo, h_lo, pq3 + 1, b);
            fold_qk_i32_avx512(i_buf[1] + 2, acc1_hi, h_hi, pq3 + 1, b);
            fold_qk_i32_avx512(i_buf[2],     acc2_lo, h_lo, pq3 + 2, b);
            fold_qk_i32_avx512(i_buf[2] + 2, acc2_hi, h_hi, pq3 + 2, b);
            continue;
        }

        __m512 h0 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0)));
        __m512 h1 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16)));
        __m512 h2 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32)));
        __m512 h3 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48)));

        #define FOLD_Q3_B(q, alo, ahi) do { \
            __m512i _slo = _mm512_sub_epi16((alo), v_bias); \
            __m512i _shi = _mm512_sub_epi16((ahi), v_bias); \
            __m512 _ls = _mm512_set1_ps(pq3[q].lut_scale_idx28[b]); \
            __m512 _q0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_slo))); \
            __m512 _q1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_slo, 1))); \
            __m512 _q2 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_shi))); \
            __m512 _q3 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_shi, 1))); \
            if (b == 0) { \
                _mm512_store_ps(f_buf[q] +  0, _mm512_mul_ps(_q0, _mm512_mul_ps(_ls, h0))); \
                _mm512_store_ps(f_buf[q] + 16, _mm512_mul_ps(_q1, _mm512_mul_ps(_ls, h1))); \
                _mm512_store_ps(f_buf[q] + 32, _mm512_mul_ps(_q2, _mm512_mul_ps(_ls, h2))); \
                _mm512_store_ps(f_buf[q] + 48, _mm512_mul_ps(_q3, _mm512_mul_ps(_ls, h3))); \
            } else if (b < 3) { \
                _mm512_store_ps(f_buf[q] +  0, _mm512_fmadd_ps(_q0, _mm512_mul_ps(_ls, h0), _mm512_load_ps(f_buf[q] +  0))); \
                _mm512_store_ps(f_buf[q] + 16, _mm512_fmadd_ps(_q1, _mm512_mul_ps(_ls, h1), _mm512_load_ps(f_buf[q] + 16))); \
                _mm512_store_ps(f_buf[q] + 32, _mm512_fmadd_ps(_q2, _mm512_mul_ps(_ls, h2), _mm512_load_ps(f_buf[q] + 32))); \
                _mm512_store_ps(f_buf[q] + 48, _mm512_fmadd_ps(_q3, _mm512_mul_ps(_ls, h3), _mm512_load_ps(f_buf[q] + 48))); \
            } else { \
                __m512 _r0 = _mm512_fmadd_ps(_q0, _mm512_mul_ps(_ls, h0), _mm512_load_ps(f_buf[q] +  0)); \
                __m512 _r1 = _mm512_fmadd_ps(_q1, _mm512_mul_ps(_ls, h1), _mm512_load_ps(f_buf[q] + 16)); \
                __m512 _r2 = _mm512_fmadd_ps(_q2, _mm512_mul_ps(_ls, h2), _mm512_load_ps(f_buf[q] + 32)); \
                __m512 _r3 = _mm512_fmadd_ps(_q3, _mm512_mul_ps(_ls, h3), _mm512_load_ps(f_buf[q] + 48)); \
                _mm512_store_si512((__m512i *)(s_out[q] +  0), pack_f32x32_to_s16_idx28_avx512(_r0, _r1)); \
                _mm512_store_si512((__m512i *)(s_out[q] + 32), pack_f32x32_to_s16_idx28_avx512(_r2, _r3)); \
            } \
        } while (0)

        FOLD_Q3_B(0, acc0_lo, acc0_hi);
        FOLD_Q3_B(1, acc1_lo, acc1_hi);
        FOLD_Q3_B(2, acc2_lo, acc2_hi);
        #undef FOLD_Q3_B
    }
    if (fixed) {
        for (int q = 0; q < 3; ++q) {
            _mm512_store_si512((__m512i *)(s_out[q] +  0), finish_qk_i32_avx512(i_buf[q],     pq3[q].qk_i32_shift));
            _mm512_store_si512((__m512i *)(s_out[q] + 32), finish_qk_i32_avx512(i_buf[q] + 2, pq3[q].qk_i32_shift));
        }
    }
}

/* 4Q VBMI scorer. Specialize the two folds around the same NF2 lookup loop. */
LUT_KV_ALWAYS_INLINE void score_k_page64_4q_core(const prepared_q_t * restrict pq4,
                                                const lut_k_page64_t * restrict kp,
                                                int16_t s_out[][64], int fixed) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    const __m512i v_10   = _mm512_set1_epi8(0x10);
    const __m512i v_20   = _mm512_set1_epi8(0x20);
    const __m512i v_30   = _mm512_set1_epi8(0x30);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    const __m512i v_bias = _mm512_set1_epi16(1008);

    float f_buf[4][64] __attribute__((aligned(64)));
    __m512i i_buf[4][4];

    for (int b = 0; b < 4; ++b) {
        __m512i acc0_lo = _mm512_setzero_si512(), acc0_hi = _mm512_setzero_si512();
        __m512i acc1_lo = _mm512_setzero_si512(), acc1_hi = _mm512_setzero_si512();
        __m512i acc2_lo = _mm512_setzero_si512(), acc2_hi = _mm512_setzero_si512();
        __m512i acc3_lo = _mm512_setzero_si512(), acc3_hi = _mm512_setzero_si512();

        #pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            __m512i pk_a   = _mm512_load_si512(kp->codes[b][2 * k + 0]);
            __m512i pk_b   = _mm512_load_si512(kp->codes[b][2 * k + 1]);
            __m512i idx0_a = _mm512_and_si512(pk_a, v_0f);
            __m512i idx1_a = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_a, 4), v_0f, v_10, 0xEA);
            __m512i idx0_b = _mm512_ternarylogic_epi32(pk_b, v_0f, v_20, 0xEA);
            __m512i idx1_b = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_b, 4), v_0f, v_30, 0xEA);

            #define ACC_Q4_VPERMB(qi, alo, ahi) do { \
                __m512i _z  = _mm512_load_si512((const __m512i *)pq4[qi].lut_u8[b][4 * k]); \
                __m512i _ua = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, _z), _mm512_permutexvar_epi8(idx1_a, _z)); \
                __m512i _ub = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, _z), _mm512_permutexvar_epi8(idx1_b, _z)); \
                (alo) = _mm512_add_epi16((alo), _mm512_and_si512(_ua, v_00ff)); \
                (ahi) = _mm512_add_epi16((ahi), _mm512_srli_epi16(_ua, 8)); \
                (alo) = _mm512_add_epi16((alo), _mm512_and_si512(_ub, v_00ff)); \
                (ahi) = _mm512_add_epi16((ahi), _mm512_srli_epi16(_ub, 8)); \
            } while (0)

            ACC_Q4_VPERMB(0, acc0_lo, acc0_hi);
            ACC_Q4_VPERMB(1, acc1_lo, acc1_hi);
            ACC_Q4_VPERMB(2, acc2_lo, acc2_hi);
            ACC_Q4_VPERMB(3, acc3_lo, acc3_hi);
            #undef ACC_Q4_VPERMB
            /* Keep the unrolled lookup reductions in registers across k steps.
             * Otherwise GCC 11 materializes many partial sums on the stack. */
            if (fixed) {
                __asm__("" : "+v"(acc0_lo), "+v"(acc1_lo), "+v"(acc2_lo), "+v"(acc3_lo),
                             "+v"(acc0_hi), "+v"(acc1_hi), "+v"(acc2_hi), "+v"(acc3_hi));
            }
        }

        if (fixed) {
            __m512i h_lo = _mm512_load_si512(kp->fixed_scales[b]);
            __m512i h_hi = _mm512_load_si512(kp->fixed_scales[b] + 32);
#define I32_FOLD(q) do { \
            fold_qk_i32_avx512(i_buf[q], acc##q##_lo, h_lo, pq4 + q, b); \
            fold_qk_i32_avx512(i_buf[q] + 2, acc##q##_hi, h_hi, pq4 + q, b); \
        } while (0)
            I32_FOLD(0);
            I32_FOLD(1);
            I32_FOLD(2);
            I32_FOLD(3);
#undef I32_FOLD
            continue;
        }

        __m512 h0 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0)));
        __m512 h1 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16)));
        __m512 h2 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32)));
        __m512 h3 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48)));

        #define FOLD_Q4_B(q, alo, ahi) do { \
            __m512i _slo = _mm512_sub_epi16((alo), v_bias); \
            __m512i _shi = _mm512_sub_epi16((ahi), v_bias); \
            __m512 _ls = _mm512_set1_ps(pq4[q].lut_scale_idx28[b]); \
            __m512 _q0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_slo))); \
            __m512 _q1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_slo, 1))); \
            __m512 _q2 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_shi))); \
            __m512 _q3 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_shi, 1))); \
            if (b == 0) { \
                _mm512_store_ps(f_buf[q] +  0, _mm512_mul_ps(_q0, _mm512_mul_ps(_ls, h0))); \
                _mm512_store_ps(f_buf[q] + 16, _mm512_mul_ps(_q1, _mm512_mul_ps(_ls, h1))); \
                _mm512_store_ps(f_buf[q] + 32, _mm512_mul_ps(_q2, _mm512_mul_ps(_ls, h2))); \
                _mm512_store_ps(f_buf[q] + 48, _mm512_mul_ps(_q3, _mm512_mul_ps(_ls, h3))); \
            } else if (b < 3) { \
                _mm512_store_ps(f_buf[q] +  0, _mm512_fmadd_ps(_q0, _mm512_mul_ps(_ls, h0), _mm512_load_ps(f_buf[q] +  0))); \
                _mm512_store_ps(f_buf[q] + 16, _mm512_fmadd_ps(_q1, _mm512_mul_ps(_ls, h1), _mm512_load_ps(f_buf[q] + 16))); \
                _mm512_store_ps(f_buf[q] + 32, _mm512_fmadd_ps(_q2, _mm512_mul_ps(_ls, h2), _mm512_load_ps(f_buf[q] + 32))); \
                _mm512_store_ps(f_buf[q] + 48, _mm512_fmadd_ps(_q3, _mm512_mul_ps(_ls, h3), _mm512_load_ps(f_buf[q] + 48))); \
            } else { \
                __m512 _r0 = _mm512_fmadd_ps(_q0, _mm512_mul_ps(_ls, h0), _mm512_load_ps(f_buf[q] +  0)); \
                __m512 _r1 = _mm512_fmadd_ps(_q1, _mm512_mul_ps(_ls, h1), _mm512_load_ps(f_buf[q] + 16)); \
                __m512 _r2 = _mm512_fmadd_ps(_q2, _mm512_mul_ps(_ls, h2), _mm512_load_ps(f_buf[q] + 32)); \
                __m512 _r3 = _mm512_fmadd_ps(_q3, _mm512_mul_ps(_ls, h3), _mm512_load_ps(f_buf[q] + 48)); \
                _mm512_store_si512((__m512i *)(s_out[q] +  0), pack_f32x32_to_s16_idx28_avx512(_r0, _r1)); \
                _mm512_store_si512((__m512i *)(s_out[q] + 32), pack_f32x32_to_s16_idx28_avx512(_r2, _r3)); \
            } \
        } while (0)

        FOLD_Q4_B(0, acc0_lo, acc0_hi);
        FOLD_Q4_B(1, acc1_lo, acc1_hi);
        FOLD_Q4_B(2, acc2_lo, acc2_hi);
        FOLD_Q4_B(3, acc3_lo, acc3_hi);
        #undef FOLD_Q4_B
    }
    if (fixed) {
        for (int q = 0; q < 4; ++q) {
            _mm512_store_si512(s_out[q], finish_qk_i32_avx512(i_buf[q], pq4[q].qk_i32_shift));
            _mm512_store_si512(s_out[q] + 32, finish_qk_i32_avx512(i_buf[q] + 2, pq4[q].qk_i32_shift));
        }
    }
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void score_k_page64_4q_idx28_avx512_i32(const prepared_q_t * restrict pq4,
                                           const lut_k_page64_t * restrict kp,
                                           int16_t s_out[][64]) {
    score_k_page64_4q_core(pq4, kp, s_out, 1);
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void score_k_page64_4q_idx28_avx512_fp(const prepared_q_t * restrict pq4,
                                           const lut_k_page64_t * restrict kp,
                                           int16_t s_out[][64]) {
    score_k_page64_4q_core(pq4, kp, s_out, 0);
}

LUT_KV_ALWAYS_INLINE void score_k_page64_4q_idx28_avx512(const prepared_q_t * restrict pq4,
                                           const lut_k_page64_t * restrict kp,
                                           int16_t s_out[][64]) {
    if (pq4->qk_i32_shift) score_k_page64_4q_idx28_avx512_i32(pq4, kp, s_out);
    else score_k_page64_4q_idx28_avx512_fp(pq4, kp, s_out);
}

/* ========================================================================== *
 * NF1-IP (1-bit K, 1536B page, 512B INT8 LUT) VBMI `vpermb` Leaf Scorers     *
 * Cuts K code loads & Port-5 `vpermb` lookups strictly in half (`k = 0..1`). *
 * ========================================================================== */

LUT_KV_ALWAYS_INLINE void score_k_nf1_page64_1q_idx28_avx512(const prepared_q_t * restrict pq,
                                                             const lut_k_nf1_page64_t * restrict kp,
                                                             __m512i *sub0_i16,
                                                             __m512i *sub1_i16) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    __m512i       v_10   = _mm512_set1_epi8(0x10);
    __m512i       v_20   = _mm512_set1_epi8(0x20);
    __m512i       v_30   = _mm512_set1_epi8(0x30);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    __m512i       v_bias = _mm512_set1_epi16(504);
    __asm__("" : "+v"(v_10), "+v"(v_20), "+v"(v_30), "+v"(v_bias));

    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
    __m512 f2 = _mm512_setzero_ps(), f3 = _mm512_setzero_ps();

    for (int b = 0; b < 4; ++b) {
        __m512i acc_lo = _mm512_setzero_si512();
        __m512i acc_hi = _mm512_setzero_si512();

        #pragma GCC unroll 2
        for (int k = 0; k < 2; ++k) {
            __m512i zlut   = _mm512_load_si512((const __m512i *)pq->lut_u8[b][4 * k]);
            __m512i pk_a   = _mm512_load_si512(kp->codes[b][2 * k + 0]);
            __m512i pk_b   = _mm512_load_si512(kp->codes[b][2 * k + 1]);

            __m512i idx0_a = _mm512_and_si512(pk_a, v_0f);
            __m512i idx1_a = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_a, 4), v_0f, v_10, 0xEA);
            __m512i idx0_b = _mm512_ternarylogic_epi32(pk_b, v_0f, v_20, 0xEA);
            __m512i idx1_b = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_b, 4), v_0f, v_30, 0xEA);

            __m512i u_a = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, zlut),
                                          _mm512_permutexvar_epi8(idx1_a, zlut));
            acc_lo = _mm512_add_epi16(acc_lo, _mm512_and_si512(u_a, v_00ff));
            acc_hi = _mm512_add_epi16(acc_hi, _mm512_srli_epi16(u_a, 8));

            __m512i u_b = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, zlut),
                                          _mm512_permutexvar_epi8(idx1_b, zlut));
            acc_lo = _mm512_add_epi16(acc_lo, _mm512_and_si512(u_b, v_00ff));
            acc_hi = _mm512_add_epi16(acc_hi, _mm512_srli_epi16(u_b, 8));
        }

        __m512i s_lo16 = _mm512_sub_epi16(acc_lo, v_bias);
        __m512i s_hi16 = _mm512_sub_epi16(acc_hi, v_bias);

        __m512 v_ls = _mm512_set1_ps(pq->lut_scale_idx28[b]);
        __m512 hs0 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0))));
        __m512 hs1 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16))));
        __m512 hs2 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32))));
        __m512 hs3 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48))));

        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s_lo16))),      hs0, f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s_lo16, 1))), hs1, f1);
        f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s_hi16))),      hs2, f2);
        f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s_hi16, 1))), hs3, f3);
    }

    *sub0_i16 = pack_f32x32_to_s16_idx28_avx512(f0, f1);
    *sub1_i16 = pack_f32x32_to_s16_idx28_avx512(f2, f3);
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void score_k_nf1_page64_2q_idx28_avx512(const prepared_q_t * restrict pq2,
                                               const lut_k_nf1_page64_t * restrict kp,
                                               int16_t s_out[][64]) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    __m512i       v_10   = _mm512_set1_epi8(0x10);
    __m512i       v_20   = _mm512_set1_epi8(0x20);
    __m512i       v_30   = _mm512_set1_epi8(0x30);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    __m512i       v_bias = _mm512_set1_epi16(504);
    __asm__("" : "+v"(v_10), "+v"(v_20), "+v"(v_30), "+v"(v_bias));

    __m512 f0_0 = _mm512_setzero_ps(), f0_1 = _mm512_setzero_ps();
    __m512 f0_2 = _mm512_setzero_ps(), f0_3 = _mm512_setzero_ps();
    __m512 f1_0 = _mm512_setzero_ps(), f1_1 = _mm512_setzero_ps();
    __m512 f1_2 = _mm512_setzero_ps(), f1_3 = _mm512_setzero_ps();

    for (int b = 0; b < 4; ++b) {
        __m512i acc0_lo = _mm512_setzero_si512(), acc0_hi = _mm512_setzero_si512();
        __m512i acc1_lo = _mm512_setzero_si512(), acc1_hi = _mm512_setzero_si512();

        #pragma GCC unroll 2
        for (int k = 0; k < 2; ++k) {
            __m512i pk_a   = _mm512_load_si512(kp->codes[b][2 * k + 0]);
            __m512i pk_b   = _mm512_load_si512(kp->codes[b][2 * k + 1]);
            __m512i idx0_a = _mm512_and_si512(pk_a, v_0f);
            __m512i idx1_a = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_a, 4), v_0f, v_10, 0xEA);
            __m512i idx0_b = _mm512_ternarylogic_epi32(pk_b, v_0f, v_20, 0xEA);
            __m512i idx1_b = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_b, 4), v_0f, v_30, 0xEA);

            __m512i z0 = _mm512_load_si512((const __m512i *)pq2[0].lut_u8[b][4 * k]);
            __m512i u0a = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, z0), _mm512_permutexvar_epi8(idx1_a, z0));
            __m512i u0b = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, z0), _mm512_permutexvar_epi8(idx1_b, z0));
            acc0_lo = _mm512_add_epi16(acc0_lo, _mm512_and_si512(u0a, v_00ff));
            acc0_hi = _mm512_add_epi16(acc0_hi, _mm512_srli_epi16(u0a, 8));
            acc0_lo = _mm512_add_epi16(acc0_lo, _mm512_and_si512(u0b, v_00ff));
            acc0_hi = _mm512_add_epi16(acc0_hi, _mm512_srli_epi16(u0b, 8));

            __m512i z1 = _mm512_load_si512((const __m512i *)pq2[1].lut_u8[b][4 * k]);
            __m512i u1a = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, z1), _mm512_permutexvar_epi8(idx1_a, z1));
            __m512i u1b = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, z1), _mm512_permutexvar_epi8(idx1_b, z1));
            acc1_lo = _mm512_add_epi16(acc1_lo, _mm512_and_si512(u1a, v_00ff));
            acc1_hi = _mm512_add_epi16(acc1_hi, _mm512_srli_epi16(u1a, 8));
            acc1_lo = _mm512_add_epi16(acc1_lo, _mm512_and_si512(u1b, v_00ff));
            acc1_hi = _mm512_add_epi16(acc1_hi, _mm512_srli_epi16(u1b, 8));
        }

        __m512 h0 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0)));
        __m512 h1 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16)));
        __m512 h2 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32)));
        __m512 h3 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48)));

        __m512i s0_lo = _mm512_sub_epi16(acc0_lo, v_bias), s0_hi = _mm512_sub_epi16(acc0_hi, v_bias);
        __m512 ls0 = _mm512_set1_ps(pq2[0].lut_scale_idx28[b]);
        f0_0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s0_lo))),      _mm512_mul_ps(ls0, h0), f0_0);
        f0_1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s0_lo, 1))), _mm512_mul_ps(ls0, h1), f0_1);
        f0_2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s0_hi))),      _mm512_mul_ps(ls0, h2), f0_2);
        f0_3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s0_hi, 1))), _mm512_mul_ps(ls0, h3), f0_3);

        __m512i s1_lo = _mm512_sub_epi16(acc1_lo, v_bias), s1_hi = _mm512_sub_epi16(acc1_hi, v_bias);
        __m512 ls1 = _mm512_set1_ps(pq2[1].lut_scale_idx28[b]);
        f1_0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s1_lo))),      _mm512_mul_ps(ls1, h0), f1_0);
        f1_1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s1_lo, 1))), _mm512_mul_ps(ls1, h1), f1_1);
        f1_2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s1_hi))),      _mm512_mul_ps(ls1, h2), f1_2);
        f1_3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s1_hi, 1))), _mm512_mul_ps(ls1, h3), f1_3);
    }

    _mm512_store_si512((__m512i *)(s_out[0] +  0), pack_f32x32_to_s16_idx28_avx512(f0_0, f0_1));
    _mm512_store_si512((__m512i *)(s_out[0] + 32), pack_f32x32_to_s16_idx28_avx512(f0_2, f0_3));
    _mm512_store_si512((__m512i *)(s_out[1] +  0), pack_f32x32_to_s16_idx28_avx512(f1_0, f1_1));
    _mm512_store_si512((__m512i *)(s_out[1] + 32), pack_f32x32_to_s16_idx28_avx512(f1_2, f1_3));
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void score_k_nf1_page64_3q_idx28_avx512(const prepared_q_t * restrict pq3,
                                               const lut_k_nf1_page64_t * restrict kp,
                                               int16_t s_out[][64]) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    __m512i       v_10   = _mm512_set1_epi8(0x10);
    __m512i       v_20   = _mm512_set1_epi8(0x20);
    __m512i       v_30   = _mm512_set1_epi8(0x30);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    __m512i       v_bias = _mm512_set1_epi16(504);
    __asm__("" : "+v"(v_10), "+v"(v_20), "+v"(v_30), "+v"(v_bias));

    float f_buf[3][64] __attribute__((aligned(64)));

    for (int b = 0; b < 4; ++b) {
        __m512i acc0_lo = _mm512_setzero_si512(), acc0_hi = _mm512_setzero_si512();
        __m512i acc1_lo = _mm512_setzero_si512(), acc1_hi = _mm512_setzero_si512();
        __m512i acc2_lo = _mm512_setzero_si512(), acc2_hi = _mm512_setzero_si512();

        #pragma GCC unroll 2
        for (int k = 0; k < 2; ++k) {
            __m512i pk_a   = _mm512_load_si512(kp->codes[b][2 * k + 0]);
            __m512i pk_b   = _mm512_load_si512(kp->codes[b][2 * k + 1]);
            __m512i idx0_a = _mm512_and_si512(pk_a, v_0f);
            __m512i idx1_a = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_a, 4), v_0f, v_10, 0xEA);
            __m512i idx0_b = _mm512_ternarylogic_epi32(pk_b, v_0f, v_20, 0xEA);
            __m512i idx1_b = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_b, 4), v_0f, v_30, 0xEA);

            #define ACC_NF1_Q3_VPERMB(qi, alo, ahi) do { \
                __m512i _z  = _mm512_load_si512((const __m512i *)pq3[qi].lut_u8[b][4 * k]); \
                __m512i _ua = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, _z), _mm512_permutexvar_epi8(idx1_a, _z)); \
                __m512i _ub = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, _z), _mm512_permutexvar_epi8(idx1_b, _z)); \
                (alo) = _mm512_add_epi16((alo), _mm512_and_si512(_ua, v_00ff)); \
                (ahi) = _mm512_add_epi16((ahi), _mm512_srli_epi16(_ua, 8)); \
                (alo) = _mm512_add_epi16((alo), _mm512_and_si512(_ub, v_00ff)); \
                (ahi) = _mm512_add_epi16((ahi), _mm512_srli_epi16(_ub, 8)); \
            } while (0)

            ACC_NF1_Q3_VPERMB(0, acc0_lo, acc0_hi);
            ACC_NF1_Q3_VPERMB(1, acc1_lo, acc1_hi);
            ACC_NF1_Q3_VPERMB(2, acc2_lo, acc2_hi);
            #undef ACC_NF1_Q3_VPERMB
        }

        __m512 h0 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0)));
        __m512 h1 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16)));
        __m512 h2 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32)));
        __m512 h3 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48)));

        #define FOLD_NF1_Q3_B(q, alo, ahi) do { \
            __m512i _slo = _mm512_sub_epi16((alo), v_bias); \
            __m512i _shi = _mm512_sub_epi16((ahi), v_bias); \
            __m512 _ls = _mm512_set1_ps(pq3[q].lut_scale_idx28[b]); \
            __m512 _q0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_slo))); \
            __m512 _q1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_slo, 1))); \
            __m512 _q2 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_shi))); \
            __m512 _q3 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_shi, 1))); \
            if (b == 0) { \
                _mm512_store_ps(f_buf[q] +  0, _mm512_mul_ps(_q0, _mm512_mul_ps(_ls, h0))); \
                _mm512_store_ps(f_buf[q] + 16, _mm512_mul_ps(_q1, _mm512_mul_ps(_ls, h1))); \
                _mm512_store_ps(f_buf[q] + 32, _mm512_mul_ps(_q2, _mm512_mul_ps(_ls, h2))); \
                _mm512_store_ps(f_buf[q] + 48, _mm512_mul_ps(_q3, _mm512_mul_ps(_ls, h3))); \
            } else if (b < 3) { \
                _mm512_store_ps(f_buf[q] +  0, _mm512_fmadd_ps(_q0, _mm512_mul_ps(_ls, h0), _mm512_load_ps(f_buf[q] +  0))); \
                _mm512_store_ps(f_buf[q] + 16, _mm512_fmadd_ps(_q1, _mm512_mul_ps(_ls, h1), _mm512_load_ps(f_buf[q] + 16))); \
                _mm512_store_ps(f_buf[q] + 32, _mm512_fmadd_ps(_q2, _mm512_mul_ps(_ls, h2), _mm512_load_ps(f_buf[q] + 32))); \
                _mm512_store_ps(f_buf[q] + 48, _mm512_fmadd_ps(_q3, _mm512_mul_ps(_ls, h3), _mm512_load_ps(f_buf[q] + 48))); \
            } else { \
                __m512 _r0 = _mm512_fmadd_ps(_q0, _mm512_mul_ps(_ls, h0), _mm512_load_ps(f_buf[q] +  0)); \
                __m512 _r1 = _mm512_fmadd_ps(_q1, _mm512_mul_ps(_ls, h1), _mm512_load_ps(f_buf[q] + 16)); \
                __m512 _r2 = _mm512_fmadd_ps(_q2, _mm512_mul_ps(_ls, h2), _mm512_load_ps(f_buf[q] + 32)); \
                __m512 _r3 = _mm512_fmadd_ps(_q3, _mm512_mul_ps(_ls, h3), _mm512_load_ps(f_buf[q] + 48)); \
                _mm512_store_si512((__m512i *)(s_out[q] +  0), pack_f32x32_to_s16_idx28_avx512(_r0, _r1)); \
                _mm512_store_si512((__m512i *)(s_out[q] + 32), pack_f32x32_to_s16_idx28_avx512(_r2, _r3)); \
            } \
        } while (0)

        FOLD_NF1_Q3_B(0, acc0_lo, acc0_hi);
        FOLD_NF1_Q3_B(1, acc1_lo, acc1_hi);
        FOLD_NF1_Q3_B(2, acc2_lo, acc2_hi);
        #undef FOLD_NF1_Q3_B
    }
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void score_k_nf1_page64_4q_idx28_avx512(const prepared_q_t * restrict pq4,
                                               const lut_k_nf1_page64_t * restrict kp,
                                               int16_t s_out[][64]) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    __m512i       v_10   = _mm512_set1_epi8(0x10);
    __m512i       v_20   = _mm512_set1_epi8(0x20);
    __m512i       v_30   = _mm512_set1_epi8(0x30);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    __m512i       v_bias = _mm512_set1_epi16(504);
    __asm__("" : "+v"(v_10), "+v"(v_20), "+v"(v_30), "+v"(v_bias));

    float f_buf[4][64] __attribute__((aligned(64)));

    for (int b = 0; b < 4; ++b) {
        __m512i acc0_lo = _mm512_setzero_si512(), acc0_hi = _mm512_setzero_si512();
        __m512i acc1_lo = _mm512_setzero_si512(), acc1_hi = _mm512_setzero_si512();
        __m512i acc2_lo = _mm512_setzero_si512(), acc2_hi = _mm512_setzero_si512();
        __m512i acc3_lo = _mm512_setzero_si512(), acc3_hi = _mm512_setzero_si512();

        #pragma GCC unroll 2
        for (int k = 0; k < 2; ++k) {
            __m512i pk_a   = _mm512_load_si512(kp->codes[b][2 * k + 0]);
            __m512i pk_b   = _mm512_load_si512(kp->codes[b][2 * k + 1]);
            __m512i idx0_a = _mm512_and_si512(pk_a, v_0f);
            __m512i idx1_a = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_a, 4), v_0f, v_10, 0xEA);
            __m512i idx0_b = _mm512_ternarylogic_epi32(pk_b, v_0f, v_20, 0xEA);
            __m512i idx1_b = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk_b, 4), v_0f, v_30, 0xEA);

            #define ACC_NF1_Q4_VPERMB(qi, alo, ahi) do { \
                __m512i _z  = _mm512_load_si512((const __m512i *)pq4[qi].lut_u8[b][4 * k]); \
                __m512i _ua = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_a, _z), _mm512_permutexvar_epi8(idx1_a, _z)); \
                __m512i _ub = _mm512_add_epi8(_mm512_permutexvar_epi8(idx0_b, _z), _mm512_permutexvar_epi8(idx1_b, _z)); \
                (alo) = _mm512_add_epi16((alo), _mm512_and_si512(_ua, v_00ff)); \
                (ahi) = _mm512_add_epi16((ahi), _mm512_srli_epi16(_ua, 8)); \
                (alo) = _mm512_add_epi16((alo), _mm512_and_si512(_ub, v_00ff)); \
                (ahi) = _mm512_add_epi16((ahi), _mm512_srli_epi16(_ub, 8)); \
            } while (0)

            ACC_NF1_Q4_VPERMB(0, acc0_lo, acc0_hi);
            ACC_NF1_Q4_VPERMB(1, acc1_lo, acc1_hi);
            ACC_NF1_Q4_VPERMB(2, acc2_lo, acc2_hi);
            ACC_NF1_Q4_VPERMB(3, acc3_lo, acc3_hi);
            #undef ACC_NF1_Q4_VPERMB
        }

        __m512 h0 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0)));
        __m512 h1 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16)));
        __m512 h2 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32)));
        __m512 h3 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48)));

        #define FOLD_NF1_Q4_B(q, alo, ahi) do { \
            __m512i _slo = _mm512_sub_epi16((alo), v_bias); \
            __m512i _shi = _mm512_sub_epi16((ahi), v_bias); \
            __m512 _ls = _mm512_set1_ps(pq4[q].lut_scale_idx28[b]); \
            __m512 _q0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_slo))); \
            __m512 _q1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_slo, 1))); \
            __m512 _q2 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_shi))); \
            __m512 _q3 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_shi, 1))); \
            if (b == 0) { \
                _mm512_store_ps(f_buf[q] +  0, _mm512_mul_ps(_q0, _mm512_mul_ps(_ls, h0))); \
                _mm512_store_ps(f_buf[q] + 16, _mm512_mul_ps(_q1, _mm512_mul_ps(_ls, h1))); \
                _mm512_store_ps(f_buf[q] + 32, _mm512_mul_ps(_q2, _mm512_mul_ps(_ls, h2))); \
                _mm512_store_ps(f_buf[q] + 48, _mm512_mul_ps(_q3, _mm512_mul_ps(_ls, h3))); \
            } else if (b < 3) { \
                _mm512_store_ps(f_buf[q] +  0, _mm512_fmadd_ps(_q0, _mm512_mul_ps(_ls, h0), _mm512_load_ps(f_buf[q] +  0))); \
                _mm512_store_ps(f_buf[q] + 16, _mm512_fmadd_ps(_q1, _mm512_mul_ps(_ls, h1), _mm512_load_ps(f_buf[q] + 16))); \
                _mm512_store_ps(f_buf[q] + 32, _mm512_fmadd_ps(_q2, _mm512_mul_ps(_ls, h2), _mm512_load_ps(f_buf[q] + 32))); \
                _mm512_store_ps(f_buf[q] + 48, _mm512_fmadd_ps(_q3, _mm512_mul_ps(_ls, h3), _mm512_load_ps(f_buf[q] + 48))); \
            } else { \
                __m512 _r0 = _mm512_fmadd_ps(_q0, _mm512_mul_ps(_ls, h0), _mm512_load_ps(f_buf[q] +  0)); \
                __m512 _r1 = _mm512_fmadd_ps(_q1, _mm512_mul_ps(_ls, h1), _mm512_load_ps(f_buf[q] + 16)); \
                __m512 _r2 = _mm512_fmadd_ps(_q2, _mm512_mul_ps(_ls, h2), _mm512_load_ps(f_buf[q] + 32)); \
                __m512 _r3 = _mm512_fmadd_ps(_q3, _mm512_mul_ps(_ls, h3), _mm512_load_ps(f_buf[q] + 48)); \
                _mm512_store_si512((__m512i *)(s_out[q] +  0), pack_f32x32_to_s16_idx28_avx512(_r0, _r1)); \
                _mm512_store_si512((__m512i *)(s_out[q] + 32), pack_f32x32_to_s16_idx28_avx512(_r2, _r3)); \
            } \
        } while (0)

        FOLD_NF1_Q4_B(0, acc0_lo, acc0_hi);
        FOLD_NF1_Q4_B(1, acc1_lo, acc1_hi);
        FOLD_NF1_Q4_B(2, acc2_lo, acc2_hi);
        FOLD_NF1_Q4_B(3, acc3_lo, acc3_hi);
        #undef FOLD_NF1_Q4_B
    }
}

/* Vectorized 8-ZMM AVX-512 dot product for raw FP16-rounded K tail (`R = 128`). */
LUT_KV_TARGET_AVX512
static void score_k_tail_idx28_avx512(const float * restrict q_raw_scaled_idx28,
                                      float q_mu_idx28,
                                      const float * restrict k_tail,
                                      int page_cnt,
                                      int16_t scores[64]) {
    __m512 q0 = _mm512_load_ps(q_raw_scaled_idx28 +   0);
    __m512 q1 = _mm512_load_ps(q_raw_scaled_idx28 +  16);
    __m512 q2 = _mm512_load_ps(q_raw_scaled_idx28 +  32);
    __m512 q3 = _mm512_load_ps(q_raw_scaled_idx28 +  48);
    __m512 q4 = _mm512_load_ps(q_raw_scaled_idx28 +  64);
    __m512 q5 = _mm512_load_ps(q_raw_scaled_idx28 +  80);
    __m512 q6 = _mm512_load_ps(q_raw_scaled_idx28 +  96);
    __m512 q7 = _mm512_load_ps(q_raw_scaled_idx28 + 112);

    for (int t = 0; t < page_cnt; ++t) {
        const float *kr = k_tail + (size_t)t * LUT_KV_D_HEAD;
        __m512 a0 = _mm512_mul_ps(q0, _mm512_loadu_ps(kr +   0));
        __m512 a1 = _mm512_mul_ps(q1, _mm512_loadu_ps(kr +  16));
        __m512 a2 = _mm512_mul_ps(q2, _mm512_loadu_ps(kr +  32));
        __m512 a3 = _mm512_mul_ps(q3, _mm512_loadu_ps(kr +  48));
        a0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr +  64), a0);
        a1 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(kr +  80), a1);
        a2 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(kr +  96), a2);
        a3 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(kr + 112), a3);
        float dot = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
        scores[t] = float_idx28_to_i16_sat(dot - q_mu_idx28);
    }
    for (int t = page_cnt; t < 64; ++t) scores[t] = INT16_MIN;
}

/* Pure-integer 64-weight MXFP4 encoder using `_mm512_test_epi8_mask` (`vptestmb`). */
LUT_KV_ALWAYS_INLINE __mmask64 encode_64_mxfp4_weights_idx28_avx512(
    __m512i ut_a, int16_t bias_a, __mmask32 nz_a,
    __m512i ut_b, int16_t bias_b, __mmask32 nz_b,
    __m512i lut_lo, __m512i lut_hi,
    uint8_t * restrict dst64) {
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_127  = _mm512_set1_epi8(127);

    __m256i idx_a = _mm512_cvtusepi16_epi8(
        _mm512_max_epi16(_mm512_subs_epi16(ut_a, _mm512_set1_epi16(bias_a)), v_zero));
    __m256i idx_b = _mm512_cvtusepi16_epi8(
        _mm512_max_epi16(_mm512_subs_epi16(ut_b, _mm512_set1_epi16(bias_b)), v_zero));

    __m512i idx = _mm512_min_epu8(
        _mm512_inserti64x4(_mm512_castsi256_si512(idx_a), idx_b, 1), v_127);

    __mmask64 valid_m = ((uint64_t)nz_a) | (((uint64_t)nz_b) << 32);
    __m512i p2 = _mm512_maskz_permutex2var_epi8(valid_m, lut_lo, idx, lut_hi);
    _mm512_store_si512(dst64, p2);
    return _mm512_test_epi8_mask(p2, p2);
}

LUT_KV_ALWAYS_INLINE __mmask32 encode_32_mxfp4_weights_idx28_avx512(
    __m512i ut_a, int16_t bias_a, __mmask32 nz_a,
    __m512i lut_lo, __m512i lut_hi,
    uint8_t * restrict dst32) {
    const __m512i v_zero = _mm512_setzero_si512();
    const __m256i v_127y = _mm256_set1_epi8(127);

    __m256i idx_a = _mm256_min_epu8(
        _mm512_cvtusepi16_epi8(_mm512_max_epi16(_mm512_subs_epi16(ut_a, _mm512_set1_epi16(bias_a)), v_zero)),
        v_127y);
    __m512i p2 = _mm512_maskz_permutex2var_epi8((__mmask64)nz_a, lut_lo,
                                                _mm512_castsi256_si512(idx_a), lut_hi);
    __m256i p2_lo = _mm512_castsi512_si256(p2);
    _mm256_store_si256((__m256i *)dst32, p2_lo);
    return _mm256_test_epi8_mask(p2_lo, p2_lo);
}

/* Fused 64-token (2 x 32) denominator mass lookup in ONE 512-bit `vpermi2b` + ONE `vpsadbw`. */
LUT_KV_ALWAYS_INLINE void encode_64_denom_sums_idx28_avx512(
    __m512i u_a, int16_t bias_a, __mmask32 vm_a,
    __m512i u_b, int16_t bias_b, __mmask32 vm_b,
    __m512i lut_lo, __m512i lut_hi,
    int * restrict sum_a, int * restrict sum_b) {
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_127  = _mm512_set1_epi8(127);

    __m256i idx_a = _mm512_cvtusepi16_epi8(
        _mm512_max_epi16(_mm512_subs_epi16(u_a, _mm512_set1_epi16(bias_a)), v_zero));
    __m256i idx_b = _mm512_cvtusepi16_epi8(
        _mm512_max_epi16(_mm512_subs_epi16(u_b, _mm512_set1_epi16(bias_b)), v_zero));
    __m512i idx = _mm512_min_epu8(
        _mm512_inserti64x4(_mm512_castsi256_si512(idx_a), idx_b, 1), v_127);

    __mmask64 valid_m = ((uint64_t)vm_a) | (((uint64_t)vm_b) << 32);
    __m512i p2  = _mm512_maskz_permutex2var_epi8(valid_m, lut_lo, idx, lut_hi);
    __m512i sad = _mm512_sad_epu8(p2, v_zero);
    __m256i sad_lo = _mm512_castsi512_si256(sad);
    __m256i sad_hi = _mm512_extracti64x4_epi64(sad, 1);
    __m128i a128   = _mm_add_epi64(_mm256_castsi256_si128(sad_lo), _mm256_extracti128_si256(sad_lo, 1));
    __m128i b128   = _mm_add_epi64(_mm256_castsi256_si128(sad_hi), _mm256_extracti128_si256(sad_hi, 1));
    *sum_a = (int)_mm_cvtsi128_si64(a128) + (int)_mm_extract_epi64(a128, 1);
    *sum_b = (int)_mm_cvtsi128_si64(b128) + (int)_mm_extract_epi64(b128, 1);
}

LUT_KV_ALWAYS_INLINE int encode_32_denom_sum_idx28_avx512(
    __m512i u_i16, int16_t bias28, __mmask32 valid_m,
    __m512i lut_lo, __m512i lut_hi) {
    const __m512i v_zero = _mm512_setzero_si512();
    const __m256i v_127y = _mm256_set1_epi8(127);

    __m256i idx256 = _mm256_min_epu8(
        _mm512_cvtusepi16_epi8(_mm512_max_epi16(_mm512_subs_epi16(u_i16, _mm512_set1_epi16(bias28)), v_zero)),
        v_127y);

    __m512i p2 = _mm512_maskz_permutex2var_epi8((__mmask64)valid_m, lut_lo,
                                                _mm512_castsi256_si512(idx256), lut_hi);
    __m256i sad_lo = _mm256_sad_epu8(_mm512_castsi512_si256(p2), _mm256_setzero_si256());
    __m128i a128   = _mm_add_epi64(_mm256_castsi256_si128(sad_lo), _mm256_extracti128_si256(sad_lo, 1));
    return (int)_mm_cvtsi128_si64(a128) + (int)_mm_extract_epi64(a128, 1);
}

LUT_KV_ALWAYS_INLINE void fuse_v_exp32_idx28_avx512(__m512i u_i16,
                                                    const uint8_t exp32[32],
                                                    __mmask32 valid_m,
                                                    __m512i *ut_out,
                                                    __mmask32 *nz_out,
                                                    int16_t *p_tilde_out) {
    __m256i raw = _mm256_loadu_si256((const __m256i *)exp32);
    __mmask32 nz = valid_m & _mm256_cmpneq_epu8_mask(raw, _mm256_setzero_si256());
    __m512i ev28 = _mm512_mullo_epi16(
        _mm512_sub_epi16(_mm512_cvtepu8_epi16(raw), _mm512_set1_epi16(127)),
        _mm512_set1_epi16(28));
    __m512i sum = _mm512_max_epi16(_mm512_adds_epi16(u_i16, ev28), _mm512_set1_epi16(-32767));
    __m512i r = _mm512_mask_mov_epi16(_mm512_set1_epi16(INT16_MIN), nz, sum);
    *ut_out = r;
    *nz_out = nz;
    *p_tilde_out = hmax_epi16_512(r);
}

/* Single-query page Softmax + V-exp + VNNI PV with register-pinned `f0..f7`. */
LUT_KV_ALWAYS_INLINE void eval_page_softp_pv_idx28_avx512(
    __m512i sub0_i16, __m512i sub1_i16, int page_cnt,
    const lut_v_page64_t * restrict vp,
    int32_t tau_idx28,
    __m512i lut_lo, __m512i lut_hi, __m512i v_s8_lut, __m512i v_0f,
    int * restrict has_max_io, int16_t * restrict row_max_io,
    float * restrict denom_io,
    __m512 *f0, __m512 *f1, __m512 *f2, __m512 *f3,
    __m512 *f4, __m512 *f5, __m512 *f6, __m512 *f7,
    lut_kv_profile_t * restrict prof) {
    int cnt_arr[2] = { page_cnt < 32 ? page_cnt : 32, page_cnt > 32 ? (page_cnt - 32) : 0 };
    __mmask32 vm0 = cnt_arr[0] >= 32 ? 0xFFFFFFFFu : ((1u << cnt_arr[0]) - 1u);
    __mmask32 vm1 = cnt_arr[1] >= 32 ? 0xFFFFFFFFu : (cnt_arr[1] > 0 ? ((1u << cnt_arr[1]) - 1u) : 0u);
    if (__builtin_expect(page_cnt < 64, 0)) {
        const __m512i vninf = _mm512_set1_epi16(INT16_MIN);
        sub0_i16 = _mm512_mask_mov_epi16(vninf, vm0, sub0_i16);
        sub1_i16 = _mm512_mask_mov_epi16(vninf, vm1, sub1_i16);
    }

    int16_t p_sub_arr[2] = {
        hmax_epi16_512(sub0_i16),
        cnt_arr[1] > 0 ? hmax_epi16_512(sub1_i16) : (int16_t)INT16_MIN
    };
    int16_t page_max = (cnt_arr[1] > 0 && p_sub_arr[1] > p_sub_arr[0]) ? p_sub_arr[1] : p_sub_arr[0];
    int n_subs = (cnt_arr[1] > 0) ? 2 : 1;

    if (__builtin_expect(prof != NULL, 0)) prof->pages_total++;

    int     has_max     = *has_max_io;
    int16_t row_max_i16 = *row_max_io;
    float   denominator = *denom_io;

    if (has_max && ((int32_t)page_max - (int32_t)row_max_i16) < tau_idx28) {
        if (__builtin_expect(prof != NULL, 0)) {
            prof->pages_skipped++;
            prof->groups_total   += (uint64_t)n_subs;
            prof->groups_skipped += (uint64_t)n_subs;
        }
        return;
    }

    __m512i sub_vecs[2]   = { sub0_i16, sub1_i16 };
    __mmask32 vm_arr[2]   = { vm0, vm1 };

    if (__builtin_expect(n_subs == 2 && has_max &&
                         p_sub_arr[0] <= row_max_i16 && p_sub_arr[1] <= row_max_i16 &&
                         ((int32_t)p_sub_arr[0] - (int32_t)row_max_i16) >= tau_idx28 &&
                         ((int32_t)p_sub_arr[1] - (int32_t)row_max_i16) >= tau_idx28, 1)) {
        if (__builtin_expect(prof != NULL, 0)) prof->groups_total += 2;
        __m512i vrm = _mm512_set1_epi16(row_max_i16);
        __m512i u0  = _mm512_subs_epi16(sub0_i16, vrm);
        __m512i u1  = _mm512_subs_epi16(sub1_i16, vrm);
        int ep0 = floor_exp_idx28((int32_t)p_sub_arr[0] - (int32_t)row_max_i16);
        int ep1 = floor_exp_idx28((int32_t)p_sub_arr[1] - (int32_t)row_max_i16);
        int sum_p0 = 0, sum_p1 = 0;
        encode_64_denom_sums_idx28_avx512(
            u0, (int16_t)(28 * ep0 - 58), vm0,
            u1, (int16_t)(28 * ep1 - 58), vm1,
            lut_lo, lut_hi, &sum_p0, &sum_p1);

        __m512i u_arr[2]  = { u0, u1 };
        int     ep_arr[2] = { ep0, ep1 };
        int     sp_arr[2] = { sum_p0, sum_p1 };
        for (int sub = 0; sub < 2; ++sub) {
            if (sp_arr[sub] == 0) continue;
            denominator += fast_ldexp_sum_f32(sp_arr[sub], ep_arr[sub] - 1);
            __m512i u_i16 = u_arr[sub];
            __mmask32 vm  = vm_arr[sub];
            {
                __m512i ut0, ut1;
                __mmask32 nz0, nz1;
                int16_t pt0, pt1;
                fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][0], vm, &ut0, &nz0, &pt0);
                fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][1], vm, &ut1, &nz1, &pt1);
                int et0 = (pt0 != INT16_MIN) ? floor_exp_idx28((int32_t)pt0) : -127;
                int et1 = (pt1 != INT16_MIN) ? floor_exp_idx28((int32_t)pt1) : -127;
                uint8_t pv64[64] __attribute__((aligned(64)));
                __mmask64 nz_w = encode_64_mxfp4_weights_idx28_avx512(
                    ut0, (int16_t)(28 * et0 - 58), nz0,
                    ut1, (int16_t)(28 * et1 - 58), nz1,
                    lut_lo, lut_hi, pv64);
                if (((uint32_t)nz_w) && pt0 != INT16_MIN) {
                    vnni_pv_pair32_avx512(f0, f1, (const uint32_t *)(pv64 +  0),
                                          vp->qs[sub][0], vp->qs[sub][1], fast_pow2i_f32(et0 - 2), v_s8_lut, v_0f);
                }
                if (((uint32_t)(nz_w >> 32)) && pt1 != INT16_MIN) {
                    vnni_pv_pair32_avx512(f2, f3, (const uint32_t *)(pv64 + 32),
                                          vp->qs[sub][2], vp->qs[sub][3], fast_pow2i_f32(et1 - 2), v_s8_lut, v_0f);
                }
            }
            {
                __m512i ut2, ut3;
                __mmask32 nz2, nz3;
                int16_t pt2, pt3;
                fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][2], vm, &ut2, &nz2, &pt2);
                fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][3], vm, &ut3, &nz3, &pt3);
                int et2 = (pt2 != INT16_MIN) ? floor_exp_idx28((int32_t)pt2) : -127;
                int et3 = (pt3 != INT16_MIN) ? floor_exp_idx28((int32_t)pt3) : -127;
                uint8_t pv64[64] __attribute__((aligned(64)));
                __mmask64 nz_w = encode_64_mxfp4_weights_idx28_avx512(
                    ut2, (int16_t)(28 * et2 - 58), nz2,
                    ut3, (int16_t)(28 * et3 - 58), nz3,
                    lut_lo, lut_hi, pv64);
                if (((uint32_t)nz_w) && pt2 != INT16_MIN) {
                    vnni_pv_pair32_avx512(f4, f5, (const uint32_t *)(pv64 +  0),
                                          vp->qs[sub][4], vp->qs[sub][5], fast_pow2i_f32(et2 - 2), v_s8_lut, v_0f);
                }
                if (((uint32_t)(nz_w >> 32)) && pt3 != INT16_MIN) {
                    vnni_pv_pair32_avx512(f6, f7, (const uint32_t *)(pv64 + 32),
                                          vp->qs[sub][6], vp->qs[sub][7], fast_pow2i_f32(et3 - 2), v_s8_lut, v_0f);
                }
            }
        }
        *denom_io = denominator;
        return;
    }

    for (int sub = 0; sub < n_subs; ++sub) {
        int16_t p_sub = p_sub_arr[sub];
        if (__builtin_expect(prof != NULL, 0)) prof->groups_total++;

        if (__builtin_expect(!has_max, 0)) {
            row_max_i16 = p_sub;
            has_max     = 1;
        } else if (__builtin_expect(p_sub > row_max_i16, 0)) {
            float alpha = exp2f((float)((int32_t)row_max_i16 - (int32_t)p_sub) * (1.0f / 28.0f));
            denominator *= alpha;
            __m512 va = _mm512_set1_ps(alpha);
            *f0 = _mm512_mul_ps(*f0, va); *f1 = _mm512_mul_ps(*f1, va);
            *f2 = _mm512_mul_ps(*f2, va); *f3 = _mm512_mul_ps(*f3, va);
            *f4 = _mm512_mul_ps(*f4, va); *f5 = _mm512_mul_ps(*f5, va);
            *f6 = _mm512_mul_ps(*f6, va); *f7 = _mm512_mul_ps(*f7, va);
            row_max_i16 = p_sub;
        } else if (((int32_t)p_sub - (int32_t)row_max_i16) < tau_idx28) {
            if (__builtin_expect(prof != NULL, 0)) prof->groups_skipped++;
            continue;
        }

        __mmask32 vm  = vm_arr[sub];
        __m512i u_i16 = _mm512_subs_epi16(sub_vecs[sub], _mm512_set1_epi16(row_max_i16));
        int e_p = floor_exp_idx28((int32_t)p_sub - (int32_t)row_max_i16);
        int16_t bias_p = (int16_t)(28 * e_p - 58);

        int sum_p2 = encode_32_denom_sum_idx28_avx512(u_i16, bias_p, vm, lut_lo, lut_hi);
        if (sum_p2 == 0) continue;
        denominator += fast_ldexp_sum_f32(sum_p2, e_p - 1);

        {
            __m512i ut0, ut1;
            __mmask32 nz0, nz1;
            int16_t pt0, pt1;
            fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][0], vm, &ut0, &nz0, &pt0);
            fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][1], vm, &ut1, &nz1, &pt1);

            int et0 = (pt0 != INT16_MIN) ? floor_exp_idx28((int32_t)pt0) : -127;
            int et1 = (pt1 != INT16_MIN) ? floor_exp_idx28((int32_t)pt1) : -127;
            uint8_t pv64[64] __attribute__((aligned(64)));
            __mmask64 nz_w = encode_64_mxfp4_weights_idx28_avx512(
                ut0, (int16_t)(28 * et0 - 58), nz0,
                ut1, (int16_t)(28 * et1 - 58), nz1,
                lut_lo, lut_hi, pv64);

            if (((uint32_t)nz_w) && pt0 != INT16_MIN) {
                vnni_pv_pair32_avx512(f0, f1, (const uint32_t *)(pv64 +  0),
                                      vp->qs[sub][0], vp->qs[sub][1], fast_pow2i_f32(et0 - 2), v_s8_lut, v_0f);
            }
            if (((uint32_t)(nz_w >> 32)) && pt1 != INT16_MIN) {
                vnni_pv_pair32_avx512(f2, f3, (const uint32_t *)(pv64 + 32),
                                      vp->qs[sub][2], vp->qs[sub][3], fast_pow2i_f32(et1 - 2), v_s8_lut, v_0f);
            }
        }
        {
            __m512i ut2, ut3;
            __mmask32 nz2, nz3;
            int16_t pt2, pt3;
            fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][2], vm, &ut2, &nz2, &pt2);
            fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][3], vm, &ut3, &nz3, &pt3);

            int et2 = (pt2 != INT16_MIN) ? floor_exp_idx28((int32_t)pt2) : -127;
            int et3 = (pt3 != INT16_MIN) ? floor_exp_idx28((int32_t)pt3) : -127;
            uint8_t pv64[64] __attribute__((aligned(64)));
            __mmask64 nz_w = encode_64_mxfp4_weights_idx28_avx512(
                ut2, (int16_t)(28 * et2 - 58), nz2,
                ut3, (int16_t)(28 * et3 - 58), nz3,
                lut_lo, lut_hi, pv64);

            if (((uint32_t)nz_w) && pt2 != INT16_MIN) {
                vnni_pv_pair32_avx512(f4, f5, (const uint32_t *)(pv64 +  0),
                                      vp->qs[sub][4], vp->qs[sub][5], fast_pow2i_f32(et2 - 2), v_s8_lut, v_0f);
            }
            if (((uint32_t)(nz_w >> 32)) && pt3 != INT16_MIN) {
                vnni_pv_pair32_avx512(f6, f7, (const uint32_t *)(pv64 + 32),
                                      vp->qs[sub][6], vp->qs[sub][7], fast_pow2i_f32(et3 - 2), v_s8_lut, v_0f);
            }
        }
    }

    *has_max_io = has_max;
    *row_max_io = row_max_i16;
    *denom_io   = denominator;
}

/* Multi-query (`2..8` GQA queries) page Softmax + shared-`exp` + shared-V VNNI PV. */
LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void eval_page_softp_pv_multiq_idx28_avx512(
    int16_t scores[GQA_TILE_MAX][64],
    int q_cnt,
    int page_cnt,
    const lut_v_page64_t * restrict vp,
    int32_t tau_idx28,
    __m512i lut_lo, __m512i lut_hi, __m512i v_s8_lut, __m512i v_0f,
    int has_max[GQA_TILE_MAX],
    int16_t row_max[GQA_TILE_MAX],
    float denom[GQA_TILE_MAX],
    float (*acc_ptrs[GQA_TILE_MAX]),
    lut_kv_profile_t * restrict prof) {
    const int cnt0 = page_cnt < 32 ? page_cnt : 32;
    const int cnt1 = page_cnt > 32 ? (page_cnt - 32) : 0;
    const int n_subs = (cnt1 > 0) ? 2 : 1;
    const __mmask32 vm_arr[2] = {
        cnt0 >= 32 ? 0xFFFFFFFFu : ((1u << cnt0) - 1u),
        cnt1 >= 32 ? 0xFFFFFFFFu : (cnt1 > 0 ? ((1u << cnt1) - 1u) : 0u)
    };

    int16_t p_sub_arr[GQA_TILE_MAX][2];
    int     page_active[GQA_TILE_MAX];
    int     any_page_active = 0;

    if (__builtin_expect(page_cnt < 64, 0)) {
        const __m512i vninf = _mm512_set1_epi16(INT16_MIN);
        for (int q = 0; q < q_cnt; ++q) {
            __m512i s0 = _mm512_mask_mov_epi16(vninf, vm_arr[0], _mm512_load_si512((const __m512i *)(scores[q] +  0)));
            __m512i s1 = _mm512_mask_mov_epi16(vninf, vm_arr[1], _mm512_load_si512((const __m512i *)(scores[q] + 32)));
            _mm512_store_si512((__m512i *)(scores[q] +  0), s0);
            _mm512_store_si512((__m512i *)(scores[q] + 32), s1);
        }
    }

    for (int q = 0; q < q_cnt; ++q) {
        int16_t p0 = hmax_epi16_512(_mm512_load_si512((const __m512i *)(scores[q] +  0)));
        int16_t p1 = cnt1 > 0 ? hmax_epi16_512(_mm512_load_si512((const __m512i *)(scores[q] + 32))) : (int16_t)INT16_MIN;
        p_sub_arr[q][0] = p0;
        p_sub_arr[q][1] = p1;
        int16_t page_max = (cnt1 > 0 && p1 > p0) ? p1 : p0;
        if (__builtin_expect(prof != NULL, 0)) prof->pages_total++;
        if (has_max[q] && ((int32_t)page_max - (int32_t)row_max[q]) < tau_idx28) {
            if (__builtin_expect(prof != NULL, 0)) {
                prof->pages_skipped++;
                prof->groups_total   += (uint64_t)n_subs;
                prof->groups_skipped += (uint64_t)n_subs;
            }
            page_active[q] = 0;
        } else {
            page_active[q] = 1;
            any_page_active = 1;
        }
    }
    if (!any_page_active) return;

    const __m512i v_127     = _mm512_set1_epi16(127);
    const __m512i v_28      = _mm512_set1_epi16(28);
    const __m512i v_min_act = _mm512_set1_epi16(-32767);
    const __m512i v_ninf16  = _mm512_set1_epi16(INT16_MIN);
    const __m256i v_z256    = _mm256_setzero_si256();

    for (int sub = 0; sub < n_subs; ++sub) {
        const __mmask32 vm = vm_arr[sub];

        __m512i u_cand[GQA_TILE_MAX];
        int     ep_cand[GQA_TILE_MAX];
        int16_t bias_cand[GQA_TILE_MAX];
        int     q_cand[GQA_TILE_MAX];
        int     nc = 0;

        for (int q = 0; q < q_cnt; ++q) {
            if (!page_active[q]) continue;
            if (__builtin_expect(prof != NULL, 0)) prof->groups_total++;

            int16_t p_sub = p_sub_arr[q][sub];
            if (__builtin_expect(!has_max[q], 0)) {
                row_max[q] = p_sub;
                has_max[q] = 1;
            } else if (__builtin_expect(p_sub > row_max[q], 0)) {
                float alpha = exp2f((float)((int32_t)row_max[q] - (int32_t)p_sub) * (1.0f / 28.0f));
                denom[q] *= alpha;
                __m512 va = _mm512_set1_ps(alpha);
                float *acc = acc_ptrs[q];
                for (int j = 0; j < LUT_KV_D_HEAD; j += 16) {
                    _mm512_store_ps(acc + j, _mm512_mul_ps(_mm512_load_ps(acc + j), va));
                }
                row_max[q] = p_sub;
            } else if (((int32_t)p_sub - (int32_t)row_max[q]) < tau_idx28) {
                if (__builtin_expect(prof != NULL, 0)) prof->groups_skipped++;
                continue;
            }

            __m512i sv    = _mm512_load_si512((const __m512i *)(scores[q] + sub * 32));
            u_cand[nc]    = _mm512_subs_epi16(sv, _mm512_set1_epi16(row_max[q]));
            ep_cand[nc]   = floor_exp_idx28((int32_t)p_sub - (int32_t)row_max[q]);
            bias_cand[nc] = (int16_t)(28 * ep_cand[nc] - 58);
            q_cand[nc]    = q;
            ++nc;
        }
        if (nc == 0) continue;

        __m512i u_shifted[GQA_TILE_MAX];
        int     active_qs[GQA_TILE_MAX];
        int     na = 0;

        int ci = 0;
        for (; ci + 1 < nc; ci += 2) {
            int s0 = 0, s1 = 0;
            encode_64_denom_sums_idx28_avx512(
                u_cand[ci + 0], bias_cand[ci + 0], vm,
                u_cand[ci + 1], bias_cand[ci + 1], vm,
                lut_lo, lut_hi, &s0, &s1);
            if (s0 > 0) {
                int q0 = q_cand[ci + 0];
                denom[q0] += fast_ldexp_sum_f32(s0, ep_cand[ci + 0] - 1);
                u_shifted[na] = u_cand[ci + 0];
                active_qs[na++] = q0;
            }
            if (s1 > 0) {
                int q1 = q_cand[ci + 1];
                denom[q1] += fast_ldexp_sum_f32(s1, ep_cand[ci + 1] - 1);
                u_shifted[na] = u_cand[ci + 1];
                active_qs[na++] = q1;
            }
        }
        if (ci < nc) {
            int s0 = encode_32_denom_sum_idx28_avx512(u_cand[ci], bias_cand[ci], vm, lut_lo, lut_hi);
            if (s0 > 0) {
                int q0 = q_cand[ci];
                denom[q0] += fast_ldexp_sum_f32(s0, ep_cand[ci] - 1);
                u_shifted[na] = u_cand[ci];
                active_qs[na++] = q0;
            }
        }
        if (na == 0) continue;

        for (int b = 0; b < 4; ++b) {
            __m256i raw = _mm256_loadu_si256((const __m256i *)vp->exp[sub][b]);
            __mmask32 nz_b = vm & _mm256_cmpneq_epu8_mask(raw, v_z256);
            if (!nz_b) continue;

            __m512i ev28 = _mm512_mullo_epi16(
                _mm512_sub_epi16(_mm512_cvtepu8_epi16(raw), v_127), v_28);

            __m512i ut_arr[GQA_TILE_MAX];
            int     et_arr[GQA_TILE_MAX];
            int16_t b_arr[GQA_TILE_MAX];
            for (int ai = 0; ai < na; ++ai) {
                __m512i sum = _mm512_max_epi16(_mm512_adds_epi16(u_shifted[ai], ev28), v_min_act);
                __m512i r   = _mm512_mask_mov_epi16(v_ninf16, nz_b, sum);
                ut_arr[ai]  = r;
                int16_t pt  = hmax_epi16_512(r);
                et_arr[ai]  = floor_exp_idx28((int32_t)pt);
                b_arr[ai]   = (int16_t)(28 * et_arr[ai] - 58);
            }

            uint8_t pv_buf[GQA_TILE_MAX][32] __attribute__((aligned(64)));
            const uint32_t *pa_ptrs[GQA_TILE_MAX];
            float  blk_scales[GQA_TILE_MAX];
            float *outs_even[GQA_TILE_MAX];
            float *outs_odd[GQA_TILE_MAX];
            int    nb = 0;

            int ai = 0;
            for (; ai + 1 < na; ai += 2) {
                __mmask64 nz_w = encode_64_mxfp4_weights_idx28_avx512(
                    ut_arr[ai + 0], b_arr[ai + 0], nz_b,
                    ut_arr[ai + 1], b_arr[ai + 1], nz_b,
                    lut_lo, lut_hi, pv_buf[ai]);
                if ((uint32_t)nz_w) {
                    int q0 = active_qs[ai + 0];
                    pa_ptrs[nb]    = (const uint32_t *)pv_buf[ai + 0];
                    blk_scales[nb] = fast_pow2i_f32(et_arr[ai + 0] - 2);
                    outs_even[nb]  = acc_ptrs[q0] + (2 * b) * 16;
                    outs_odd[nb]   = acc_ptrs[q0] + (2 * b + 1) * 16;
                    ++nb;
                }
                if ((uint32_t)(nz_w >> 32)) {
                    int q1 = active_qs[ai + 1];
                    pa_ptrs[nb]    = (const uint32_t *)pv_buf[ai + 1];
                    blk_scales[nb] = fast_pow2i_f32(et_arr[ai + 1] - 2);
                    outs_even[nb]  = acc_ptrs[q1] + (2 * b) * 16;
                    outs_odd[nb]   = acc_ptrs[q1] + (2 * b + 1) * 16;
                    ++nb;
                }
            }
            if (ai < na) {
                __mmask32 nz_w = encode_32_mxfp4_weights_idx28_avx512(
                    ut_arr[ai], b_arr[ai], nz_b, lut_lo, lut_hi, pv_buf[ai]);
                if (nz_w) {
                    int q0 = active_qs[ai];
                    pa_ptrs[nb]    = (const uint32_t *)pv_buf[ai];
                    blk_scales[nb] = fast_pow2i_f32(et_arr[ai] - 2);
                    outs_even[nb]  = acc_ptrs[q0] + (2 * b) * 16;
                    outs_odd[nb]   = acc_ptrs[q0] + (2 * b + 1) * 16;
                    ++nb;
                }
            }

            if (nb > 0) {
                vnni_pv_pair32_multiq_avx512(outs_even, outs_odd, pa_ptrs, blk_scales, nb,
                                             vp->qs[sub][2 * b], vp->qs[sub][2 * b + 1],
                                             v_s8_lut, v_0f);
            }
        }
    }
}

LUT_KV_TARGET_AVX512
static void apply_raw_sink_idx28_avx512(const prepared_q_t * restrict pq,
                                        const float * restrict k_sink,
                                        int sink_cnt,
                                        int16_t s0_buf[32]) {
    const float *qp = pq->q_raw_scaled_idx28;
    __m512 q0 = _mm512_load_ps(qp +   0), q1 = _mm512_load_ps(qp +  16);
    __m512 q2 = _mm512_load_ps(qp +  32), q3 = _mm512_load_ps(qp +  48);
    __m512 q4 = _mm512_load_ps(qp +  64), q5 = _mm512_load_ps(qp +  80);
    __m512 q6 = _mm512_load_ps(qp +  96), q7 = _mm512_load_ps(qp + 112);

    for (int t = 0; t < sink_cnt; ++t) {
        const float *kr = k_sink + (size_t)t * LUT_KV_D_HEAD;
        __m512 a0 = _mm512_mul_ps(q0, _mm512_loadu_ps(kr +   0));
        __m512 a1 = _mm512_mul_ps(q1, _mm512_loadu_ps(kr +  16));
        __m512 a2 = _mm512_mul_ps(q2, _mm512_loadu_ps(kr +  32));
        __m512 a3 = _mm512_mul_ps(q3, _mm512_loadu_ps(kr +  48));
        a0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr +  64), a0);
        a1 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(kr +  80), a1);
        a2 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(kr +  96), a2);
        a3 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(kr + 112), a3);
        float dot = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
        s0_buf[t] = float_idx28_to_i16_sat(dot - pq->q_mu_idx28);
    }
}

LUT_KV_ALWAYS_INLINE void prefetch_k_page_avx512(const lut_k_page64_t *kp) {
    const char *p = (const char *)kp;
    _mm_prefetch(p +    0, _MM_HINT_T1);
    _mm_prefetch(p +  512, _MM_HINT_T1);
    _mm_prefetch(p + 1024, _MM_HINT_T1);
    _mm_prefetch(p + 1536, _MM_HINT_T1);
    _mm_prefetch(p + 2048, _MM_HINT_T1);
}

LUT_KV_ALWAYS_INLINE void prefetch_k_nf1_page_avx512(const lut_k_nf1_page64_t *kp) {
    const char *p = (const char *)kp;
    _mm_prefetch(p +    0, _MM_HINT_T1);
    _mm_prefetch(p +  512, _MM_HINT_T1);
    _mm_prefetch(p + 1024, _MM_HINT_T1);
}

LUT_KV_ALWAYS_INLINE void prefetch_v_page_avx512(const lut_v_page64_t *vp) {
    const char *p = (const char *)vp;
    _mm_prefetch((const char *)&vp->exp[0][0][0], _MM_HINT_T0);
    _mm_prefetch((const char *)&vp->exp[1][0][0], _MM_HINT_T1);
    _mm_prefetch(p +    0, _MM_HINT_T1);
    _mm_prefetch(p + 1024, _MM_HINT_T1);
    _mm_prefetch(p + 2048, _MM_HINT_T1);
    _mm_prefetch(p + 3072, _MM_HINT_T1);
}

LUT_KV_TARGET_AVX512
static void decode_query_page_range_idx28_avx512(const lut_kv_cache_t * restrict cache,
                                                 const prepared_q_t * restrict pq,
                                                 int p_start, int p_end,
                                                 int32_t tau_idx28,
                                                 int * restrict has_max_io,
                                                 int16_t * restrict row_max_io,
                                                 float * restrict denom_io,
                                                 float acc_mem[128],
                                                 lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    __m512 f0 = _mm512_load_ps(acc_mem +   0), f1 = _mm512_load_ps(acc_mem +  16);
    __m512 f2 = _mm512_load_ps(acc_mem +  32), f3 = _mm512_load_ps(acc_mem +  48);
    __m512 f4 = _mm512_load_ps(acc_mem +  64), f5 = _mm512_load_ps(acc_mem +  80);
    __m512 f6 = _mm512_load_ps(acc_mem +  96), f7 = _mm512_load_ps(acc_mem + 112);

    const int is_exact = (tau_idx28 <= -1000000);
    int full_k_pages = cache->num_full_k_pages;
    for (int p = p_start; p < p_end; ++p) {
        if (p + 2 < full_k_pages) prefetch_k_page_avx512(&cache->k_pages[p + 2]);
        if (is_exact && p + 1 < p_end) prefetch_v_page_avx512(&cache->v_pages[p + 1]);
        int base_tok = p * LUT_KV_PAGE_TOKENS;
        int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                           ? (cache->l_kv - base_tok)
                           : LUT_KV_PAGE_TOKENS;
        __m512i sub0_i16, sub1_i16;
        if (p < full_k_pages) {
            score_k_page64_1q_idx28_avx512(pq, &cache->k_pages[p], &sub0_i16, &sub1_i16);
            if (__builtin_expect(p == 0 && cache->k_sink_len > 0, 0)) {
                int sink_cnt = cache->k_sink_len < page_cnt ? cache->k_sink_len : page_cnt;
                int16_t s0_buf[32] __attribute__((aligned(64)));
                _mm512_store_si512((__m512i *)s0_buf, sub0_i16);
                apply_raw_sink_idx28_avx512(pq, cache->k_sink, sink_cnt, s0_buf);
                sub0_i16 = _mm512_load_si512((const __m512i *)s0_buf);
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            int16_t tbuf[64] __attribute__((aligned(64)));
            score_k_tail_idx28_avx512(pq->q_raw_scaled_idx28, pq->q_mu_idx28,
                                      cache->k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                      page_cnt, tbuf);
            sub0_i16 = _mm512_load_si512((const __m512i *)(tbuf +  0));
            sub1_i16 = _mm512_load_si512((const __m512i *)(tbuf + 32));
        }
        eval_page_softp_pv_idx28_avx512(
            sub0_i16, sub1_i16, page_cnt, &cache->v_pages[p], tau_idx28,
            lut_lo, lut_hi, v_s8_lut, v_0f,
            has_max_io, row_max_io, denom_io,
            &f0, &f1, &f2, &f3, &f4, &f5, &f6, &f7, prof);
    }

    _mm512_store_ps(acc_mem +   0, f0); _mm512_store_ps(acc_mem +  16, f1);
    _mm512_store_ps(acc_mem +  32, f2); _mm512_store_ps(acc_mem +  48, f3);
    _mm512_store_ps(acc_mem +  64, f4); _mm512_store_ps(acc_mem +  80, f5);
    _mm512_store_ps(acc_mem +  96, f6); _mm512_store_ps(acc_mem + 112, f7);
}

/* Per-page streaming multi-query decoder with clean zero-spill 4Q / 3Q / 2Q / 1Q leaves
 * and shared-V / shared-`exp` VNNI PV across up to `GQA_TILE_MAX = 8` sibling queries.
 */
LUT_KV_TARGET_AVX512
static void decode_multiq_page_range_idx28_avx512(const lut_k_page64_t * restrict k_pool,
                                                  const lut_v_page64_t * restrict v_pool,
                                                  const int32_t * restrict page_table,
                                                  const float * restrict k_sink,
                                                  int k_sink_len,
                                                  const float * restrict k_tail,
                                                  int full_k_pages,
                                                  int total_tokens,
                                                  const prepared_q_t * restrict pq,
                                                  int q_cnt,
                                                  int p_start,
                                                  int p_end,
                                                  int32_t tau_idx28,
                                                  int has_max[GQA_TILE_MAX],
                                                  int16_t row_max[GQA_TILE_MAX],
                                                  float denom[GQA_TILE_MAX],
                                                  float (*acc_ptrs[GQA_TILE_MAX]),
                                                  lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    const int is_exact = (tau_idx28 <= -1000000);
    int16_t scores[GQA_TILE_MAX][64] __attribute__((aligned(64)));

    for (int p = p_start; p < p_end; ++p) {
        int page_cnt = 64;
        if (total_tokens > 0 && total_tokens - 64 * p < page_cnt) page_cnt = total_tokens - 64 * p;
        if (page_cnt <= 0) break;

        if (p + 2 < p_end && p + 2 < full_k_pages) {
            int pf_k = page_table ? (int)page_table[p + 2] : (p + 2);
            prefetch_k_page_avx512(&k_pool[pf_k]);
        }
        if (is_exact && p + 1 < p_end) {
            int pf_v = page_table ? (int)page_table[p + 1] : (p + 1);
            prefetch_v_page_avx512(&v_pool[pf_v]);
        }

        int phys_p = page_table ? (int)page_table[p] : p;

        if (p < full_k_pages) {
            int q = 0;
            for (; q + 4 <= q_cnt; q += 4) {
                score_k_page64_4q_idx28_avx512(pq + q, &k_pool[phys_p], &scores[q]);
            }
            if (q + 3 <= q_cnt) {
                score_k_page64_3q_idx28_avx512(pq + q, &k_pool[phys_p], &scores[q]);
                q += 3;
            }
            if (q + 2 <= q_cnt) {
                score_k_page64_2q_idx28_avx512(pq + q, &k_pool[phys_p], &scores[q]);
                q += 2;
            }
            if (q < q_cnt) {
                __m512i s0, s1;
                score_k_page64_1q_idx28_avx512(pq + q, &k_pool[phys_p], &s0, &s1);
                _mm512_store_si512((__m512i *)(scores[q] +  0), s0);
                _mm512_store_si512((__m512i *)(scores[q] + 32), s1);
            }
            if (__builtin_expect(p == 0 && k_sink != NULL && k_sink_len > 0, 0)) {
                int sink_cnt = k_sink_len < page_cnt ? k_sink_len : page_cnt;
                for (int qi = 0; qi < q_cnt; ++qi) {
                    apply_raw_sink_idx28_avx512(pq + qi, k_sink, sink_cnt, scores[qi]);
                }
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            for (int q = 0; q < q_cnt; ++q) {
                score_k_tail_idx28_avx512(pq[q].q_raw_scaled_idx28, pq[q].q_mu_idx28,
                                          k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                          page_cnt, scores[q]);
            }
        }

        eval_page_softp_pv_multiq_idx28_avx512(
            scores, q_cnt, page_cnt, &v_pool[phys_p], tau_idx28,
            lut_lo, lut_hi, v_s8_lut, v_0f,
            has_max, row_max, denom, acc_ptrs, prof);
    }
}

LUT_KV_TARGET_AVX512
static void decode_query_page_range_nf1_idx28_avx512(const lut_kv_cache_t * restrict cache,
                                                     const prepared_q_t * restrict pq,
                                                     int p_start, int p_end,
                                                     int32_t tau_idx28,
                                                     int * restrict has_max_io,
                                                     int16_t * restrict row_max_io,
                                                     float * restrict denom_io,
                                                     float acc_mem[128],
                                                     lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    __m512 f0 = _mm512_load_ps(acc_mem +   0), f1 = _mm512_load_ps(acc_mem +  16);
    __m512 f2 = _mm512_load_ps(acc_mem +  32), f3 = _mm512_load_ps(acc_mem +  48);
    __m512 f4 = _mm512_load_ps(acc_mem +  64), f5 = _mm512_load_ps(acc_mem +  80);
    __m512 f6 = _mm512_load_ps(acc_mem +  96), f7 = _mm512_load_ps(acc_mem + 112);

    const int is_exact = (tau_idx28 <= -1000000);
    int full_k_pages = cache->num_full_k_pages;
    for (int p = p_start; p < p_end; ++p) {
        if (p + 2 < full_k_pages) prefetch_k_nf1_page_avx512(&cache->k_nf1_pages[p + 2]);
        if (is_exact && p + 1 < p_end) prefetch_v_page_avx512(&cache->v_pages[p + 1]);
        int base_tok = p * LUT_KV_PAGE_TOKENS;
        int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                           ? (cache->l_kv - base_tok)
                           : LUT_KV_PAGE_TOKENS;
        __m512i sub0_i16, sub1_i16;
        if (p < full_k_pages) {
            score_k_nf1_page64_1q_idx28_avx512(pq, &cache->k_nf1_pages[p], &sub0_i16, &sub1_i16);
            if (__builtin_expect(p == 0 && cache->k_sink_len > 0, 0)) {
                int sink_cnt = cache->k_sink_len < page_cnt ? cache->k_sink_len : page_cnt;
                int16_t s0_buf[32] __attribute__((aligned(64)));
                _mm512_store_si512((__m512i *)s0_buf, sub0_i16);
                apply_raw_sink_idx28_avx512(pq, cache->k_sink, sink_cnt, s0_buf);
                sub0_i16 = _mm512_load_si512((const __m512i *)s0_buf);
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            int16_t tbuf[64] __attribute__((aligned(64)));
            score_k_tail_idx28_avx512(pq->q_raw_scaled_idx28, pq->q_mu_idx28,
                                      cache->k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                      page_cnt, tbuf);
            sub0_i16 = _mm512_load_si512((const __m512i *)(tbuf +  0));
            sub1_i16 = _mm512_load_si512((const __m512i *)(tbuf + 32));
        }
        eval_page_softp_pv_idx28_avx512(
            sub0_i16, sub1_i16, page_cnt, &cache->v_pages[p], tau_idx28,
            lut_lo, lut_hi, v_s8_lut, v_0f,
            has_max_io, row_max_io, denom_io,
            &f0, &f1, &f2, &f3, &f4, &f5, &f6, &f7, prof);
    }

    _mm512_store_ps(acc_mem +   0, f0); _mm512_store_ps(acc_mem +  16, f1);
    _mm512_store_ps(acc_mem +  32, f2); _mm512_store_ps(acc_mem +  48, f3);
    _mm512_store_ps(acc_mem +  64, f4); _mm512_store_ps(acc_mem +  80, f5);
    _mm512_store_ps(acc_mem +  96, f6); _mm512_store_ps(acc_mem + 112, f7);
}

LUT_KV_TARGET_AVX512
static void decode_multiq_page_range_nf1_idx28_avx512(const lut_k_nf1_page64_t * restrict k_pool,
                                                      const lut_v_page64_t * restrict v_pool,
                                                      const int32_t * restrict page_table,
                                                      const float * restrict k_sink,
                                                      int k_sink_len,
                                                      const float * restrict k_tail,
                                                      int full_k_pages,
                                                      int total_tokens,
                                                      const prepared_q_t * restrict pq,
                                                      int q_cnt,
                                                      int p_start,
                                                      int p_end,
                                                      int32_t tau_idx28,
                                                      int has_max[GQA_TILE_MAX],
                                                      int16_t row_max[GQA_TILE_MAX],
                                                      float denom[GQA_TILE_MAX],
                                                      float (*acc_ptrs[GQA_TILE_MAX]),
                                                      lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    const int is_exact = (tau_idx28 <= -1000000);
    int16_t scores[GQA_TILE_MAX][64] __attribute__((aligned(64)));

    for (int p = p_start; p < p_end; ++p) {
        int page_cnt = 64;
        if (total_tokens > 0 && total_tokens - 64 * p < page_cnt) page_cnt = total_tokens - 64 * p;
        if (page_cnt <= 0) break;

        if (p + 2 < p_end && p + 2 < full_k_pages) {
            int pf_k = page_table ? (int)page_table[p + 2] : (p + 2);
            prefetch_k_nf1_page_avx512(&k_pool[pf_k]);
        }
        if (is_exact && p + 1 < p_end) {
            int pf_v = page_table ? (int)page_table[p + 1] : (p + 1);
            prefetch_v_page_avx512(&v_pool[pf_v]);
        }

        int phys_p = page_table ? (int)page_table[p] : p;

        if (p < full_k_pages) {
            int q = 0;
            for (; q + 4 <= q_cnt; q += 4) {
                score_k_nf1_page64_4q_idx28_avx512(pq + q, &k_pool[phys_p], &scores[q]);
            }
            if (q + 3 <= q_cnt) {
                score_k_nf1_page64_3q_idx28_avx512(pq + q, &k_pool[phys_p], &scores[q]);
                q += 3;
            }
            if (q + 2 <= q_cnt) {
                score_k_nf1_page64_2q_idx28_avx512(pq + q, &k_pool[phys_p], &scores[q]);
                q += 2;
            }
            if (q < q_cnt) {
                __m512i s0, s1;
                score_k_nf1_page64_1q_idx28_avx512(pq + q, &k_pool[phys_p], &s0, &s1);
                _mm512_store_si512((__m512i *)(scores[q] +  0), s0);
                _mm512_store_si512((__m512i *)(scores[q] + 32), s1);
            }
            if (__builtin_expect(p == 0 && k_sink != NULL && k_sink_len > 0, 0)) {
                int sink_cnt = k_sink_len < page_cnt ? k_sink_len : page_cnt;
                for (int qi = 0; qi < q_cnt; ++qi) {
                    apply_raw_sink_idx28_avx512(pq + qi, k_sink, sink_cnt, scores[qi]);
                }
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            for (int q = 0; q < q_cnt; ++q) {
                score_k_tail_idx28_avx512(pq[q].q_raw_scaled_idx28, pq[q].q_mu_idx28,
                                          k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                          page_cnt, scores[q]);
            }
        }

        eval_page_softp_pv_multiq_idx28_avx512(
            scores, q_cnt, page_cnt, &v_pool[phys_p], tau_idx28,
            lut_lo, lut_hi, v_s8_lut, v_0f,
            has_max, row_max, denom, acc_ptrs, prof);
    }
}

LUT_KV_TARGET_AVX512
static int lut_kv_attention_decode_avx512_impl(const lut_kv_cache_t * restrict cache,
                                               const float * restrict q_in,
                                               int n_q,
                                               float scale,
                                               float tau_log2,
                                               float * restrict out,
                                               lut_kv_profile_t * restrict prof) {
    double t_start = prof ? now_seconds() : 0.0;
    if (prof) memset(prof, 0, sizeof(*prof));

    int total_pages = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    int32_t tau_idx28 = blasst_tau_to_idx28(tau_log2);

    for (int q_base = 0; q_base < n_q; q_base += GQA_TILE_MAX) {
        int q_cnt = (n_q - q_base < GQA_TILE_MAX) ? (n_q - q_base) : GQA_TILE_MAX;
        prepared_q_t pq[GQA_TILE_MAX];
        int     has_max[GQA_TILE_MAX];
        int16_t row_max[GQA_TILE_MAX];
        float   denominator[GQA_TILE_MAX];
        float   acc_mem[GQA_TILE_MAX][128] __attribute__((aligned(64)));
        float  *acc_ptrs[GQA_TILE_MAX];

        for (int q = 0; q < q_cnt; ++q) {
            if (prepare_query_lut(cache, q_in + (size_t)(q_base + q) * LUT_KV_D_HEAD, scale, &pq[q])) return -1;
            has_max[q]     = 0;
            row_max[q]     = 0;
            denominator[q] = 0.0f;
            memset(acc_mem[q], 0, sizeof(acc_mem[q]));
            acc_ptrs[q] = acc_mem[q];
        }

        if (cache->k_bits == LUT_KV_K_BITS_NF1) {
            if (q_cnt == 1) {
                decode_query_page_range_nf1_idx28_avx512(cache, &pq[0], 0, total_pages, tau_idx28,
                                                         &has_max[0], &row_max[0], &denominator[0],
                                                         acc_mem[0], prof);
            } else {
                decode_multiq_page_range_nf1_idx28_avx512(
                    cache->k_nf1_pages, cache->v_pages, NULL,
                    cache->k_sink, cache->k_sink_len, cache->k_tail,
                    cache->num_full_k_pages, cache->l_kv,
                    pq, q_cnt, 0, total_pages, tau_idx28,
                    has_max, row_max, denominator, acc_ptrs, prof);
            }
        } else {
            if (q_cnt == 1) {
                decode_query_page_range_idx28_avx512(cache, &pq[0], 0, total_pages, tau_idx28,
                                                     &has_max[0], &row_max[0], &denominator[0],
                                                     acc_mem[0], prof);
            } else {
                decode_multiq_page_range_idx28_avx512(
                    cache->k_pages, cache->v_pages, NULL,
                    cache->k_sink, cache->k_sink_len, cache->k_tail,
                    cache->num_full_k_pages, cache->l_kv,
                    pq, q_cnt, 0, total_pages, tau_idx28,
                    has_max, row_max, denominator, acc_ptrs, prof);
            }
        }

        for (int q = 0; q < q_cnt; ++q) {
            float inv_den = denominator[q] > 0.0f ? (1.0f / denominator[q]) : 0.0f;
            __m512 v_inv = _mm512_set1_ps(inv_den);
            __m512 o0 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +   0), v_inv);
            __m512 o1 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  16), v_inv);
            __m512 o2 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  32), v_inv);
            __m512 o3 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  48), v_inv);
            __m512 o4 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  64), v_inv);
            __m512 o5 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  80), v_inv);
            __m512 o6 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  96), v_inv);
            __m512 o7 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] + 112), v_inv);

            float *dst = out + (size_t)(q_base + q) * LUT_KV_D_HEAD;
            _mm512_storeu_ps(dst +   0, o0); _mm512_storeu_ps(dst +  16, o1);
            _mm512_storeu_ps(dst +  32, o2); _mm512_storeu_ps(dst +  48, o3);
            _mm512_storeu_ps(dst +  64, o4); _mm512_storeu_ps(dst +  80, o5);
            _mm512_storeu_ps(dst +  96, o6); _mm512_storeu_ps(dst + 112, o7);
        }
    }

    _mm256_zeroupper();
    if (prof) prof->total_us = (now_seconds() - t_start) * 1e6;
    return 0;
}

/* Pure QK^T AVX-512 operator (`prepare_q` + `score_k_[nf1_]page64_{4q,3q,2q,1q}` + sink/tail). */
LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void qk_decode_1q_nf2_avx512(const lut_kv_cache_t * restrict cache,
                                    const float * restrict q_row,
                                    float scale,
                                    int16_t * restrict dst_q) {
    prepared_q_t pq;
    prepare_query_lut(cache, q_row, scale, &pq);
    const int total_pages  = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    const int full_k_pages = cache->num_full_k_pages;

    for (int p = 0; p < total_pages; ++p) {
        if (p + 2 < full_k_pages) prefetch_k_page_avx512(&cache->k_pages[p + 2]);
        int base_tok = p * LUT_KV_PAGE_TOKENS;
        int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                           ? (cache->l_kv - base_tok)
                           : LUT_KV_PAGE_TOKENS;
        int16_t *dst_p = dst_q + (size_t)p * LUT_KV_PAGE_TOKENS;
        if (p < full_k_pages) {
            __m512i sub0, sub1;
            score_k_page64_1q_idx28_avx512(&pq, &cache->k_pages[p], &sub0, &sub1);
            _mm512_storeu_si512((__m512i *)(dst_p +  0), sub0);
            _mm512_storeu_si512((__m512i *)(dst_p + 32), sub1);
            if (__builtin_expect(p == 0 && cache->k_sink_len > 0, 0)) {
                int sink_cnt = cache->k_sink_len < page_cnt ? cache->k_sink_len : page_cnt;
                apply_raw_sink_idx28_avx512(&pq, cache->k_sink, sink_cnt, dst_p);
            }
            if (__builtin_expect(page_cnt < 64, 0)) {
                for (int t = page_cnt; t < 64; ++t) dst_p[t] = INT16_MIN;
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            score_k_tail_idx28_avx512(pq.q_raw_scaled_idx28, pq.q_mu_idx28,
                                      cache->k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                      page_cnt, dst_p);
        }
    }
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void qk_decode_1q_nf1_avx512(const lut_kv_cache_t * restrict cache,
                                    const float * restrict q_row,
                                    float scale,
                                    int16_t * restrict dst_q) {
    prepared_q_t pq;
    prepare_query_lut(cache, q_row, scale, &pq);
    const int total_pages  = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    const int full_k_pages = cache->num_full_k_pages;

    /* NF1's entire 512B Query LUT fits in 8 ZMM registers (`zl00..zl31`), eliminating all
     * per-page Query LUT L1D loads across the entire KV sweep!
     */
    const __m512i zl00 = _mm512_load_si512((const __m512i *)pq.lut_u8[0][0]);
    const __m512i zl01 = _mm512_load_si512((const __m512i *)pq.lut_u8[0][4]);
    const __m512i zl10 = _mm512_load_si512((const __m512i *)pq.lut_u8[1][0]);
    const __m512i zl11 = _mm512_load_si512((const __m512i *)pq.lut_u8[1][4]);
    const __m512i zl20 = _mm512_load_si512((const __m512i *)pq.lut_u8[2][0]);
    const __m512i zl21 = _mm512_load_si512((const __m512i *)pq.lut_u8[2][4]);
    const __m512i zl30 = _mm512_load_si512((const __m512i *)pq.lut_u8[3][0]);
    const __m512i zl31 = _mm512_load_si512((const __m512i *)pq.lut_u8[3][4]);

    const __m512 v_ls0 = _mm512_set1_ps(pq.lut_scale_idx28[0]);
    const __m512 v_ls1 = _mm512_set1_ps(pq.lut_scale_idx28[1]);
    const __m512 v_ls2 = _mm512_set1_ps(pq.lut_scale_idx28[2]);
    const __m512 v_ls3 = _mm512_set1_ps(pq.lut_scale_idx28[3]);

    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    __m512i       v_10   = _mm512_set1_epi8(0x10);
    __m512i       v_20   = _mm512_set1_epi8(0x20);
    __m512i       v_30   = _mm512_set1_epi8(0x30);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    __m512i       v_bias = _mm512_set1_epi16(504);
    __asm__("" : "+v"(v_10), "+v"(v_20), "+v"(v_30), "+v"(v_bias));

    for (int p = 0; p < total_pages; ++p) {
        if (p + 2 < full_k_pages) prefetch_k_nf1_page_avx512(&cache->k_nf1_pages[p + 2]);
        int base_tok = p * LUT_KV_PAGE_TOKENS;
        int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                           ? (cache->l_kv - base_tok)
                           : LUT_KV_PAGE_TOKENS;
        int16_t *dst_p = dst_q + (size_t)p * LUT_KV_PAGE_TOKENS;
        if (p < full_k_pages) {
            const lut_k_nf1_page64_t *kp = &cache->k_nf1_pages[p];
            __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
            __m512 f2 = _mm512_setzero_ps(), f3 = _mm512_setzero_ps();

            #define NF1_1Q_REG_BLK(BI, ZL0, ZL1, VLS) do { \
                __m512i _p0 = _mm512_load_si512(kp->codes[BI][0]); \
                __m512i _p1 = _mm512_load_si512(kp->codes[BI][1]); \
                __m512i _p2 = _mm512_load_si512(kp->codes[BI][2]); \
                __m512i _p3 = _mm512_load_si512(kp->codes[BI][3]); \
                __m512i _u0 = _mm512_add_epi8( \
                    _mm512_permutexvar_epi8(_mm512_and_si512(_p0, v_0f), (ZL0)), \
                    _mm512_permutexvar_epi8(_mm512_ternarylogic_epi32(_mm512_srli_epi16(_p0, 4), v_0f, v_10, 0xEA), (ZL0))); \
                __m512i _u1 = _mm512_add_epi8( \
                    _mm512_permutexvar_epi8(_mm512_ternarylogic_epi32(_p1, v_0f, v_20, 0xEA), (ZL0)), \
                    _mm512_permutexvar_epi8(_mm512_ternarylogic_epi32(_mm512_srli_epi16(_p1, 4), v_0f, v_30, 0xEA), (ZL0))); \
                __m512i _u2 = _mm512_add_epi8( \
                    _mm512_permutexvar_epi8(_mm512_and_si512(_p2, v_0f), (ZL1)), \
                    _mm512_permutexvar_epi8(_mm512_ternarylogic_epi32(_mm512_srli_epi16(_p2, 4), v_0f, v_10, 0xEA), (ZL1))); \
                __m512i _u3 = _mm512_add_epi8( \
                    _mm512_permutexvar_epi8(_mm512_ternarylogic_epi32(_p3, v_0f, v_20, 0xEA), (ZL1)), \
                    _mm512_permutexvar_epi8(_mm512_ternarylogic_epi32(_mm512_srli_epi16(_p3, 4), v_0f, v_30, 0xEA), (ZL1))); \
                __m512i _alo = _mm512_add_epi16( \
                    _mm512_add_epi16(_mm512_and_si512(_u0, v_00ff), _mm512_and_si512(_u1, v_00ff)), \
                    _mm512_add_epi16(_mm512_and_si512(_u2, v_00ff), _mm512_and_si512(_u3, v_00ff))); \
                __m512i _ahi = _mm512_add_epi16( \
                    _mm512_add_epi16(_mm512_srli_epi16(_u0, 8), _mm512_srli_epi16(_u1, 8)), \
                    _mm512_add_epi16(_mm512_srli_epi16(_u2, 8), _mm512_srli_epi16(_u3, 8))); \
                __m512i _slo = _mm512_sub_epi16(_alo, v_bias); \
                __m512i _shi = _mm512_sub_epi16(_ahi, v_bias); \
                __m512 _hs0 = _mm512_mul_ps((VLS), _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[BI] +  0)))); \
                __m512 _hs1 = _mm512_mul_ps((VLS), _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[BI] + 16)))); \
                __m512 _hs2 = _mm512_mul_ps((VLS), _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[BI] + 32)))); \
                __m512 _hs3 = _mm512_mul_ps((VLS), _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[BI] + 48)))); \
                f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_slo))),      _hs0, f0); \
                f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_slo, 1))), _hs1, f1); \
                f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(_shi))),      _hs2, f2); \
                f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(_shi, 1))), _hs3, f3); \
            } while (0)

            NF1_1Q_REG_BLK(0, zl00, zl01, v_ls0);
            NF1_1Q_REG_BLK(1, zl10, zl11, v_ls1);
            NF1_1Q_REG_BLK(2, zl20, zl21, v_ls2);
            NF1_1Q_REG_BLK(3, zl30, zl31, v_ls3);
            #undef NF1_1Q_REG_BLK

            _mm512_storeu_si512((__m512i *)(dst_p +  0), pack_f32x32_to_s16_idx28_avx512(f0, f1));
            _mm512_storeu_si512((__m512i *)(dst_p + 32), pack_f32x32_to_s16_idx28_avx512(f2, f3));
            if (__builtin_expect(p == 0 && cache->k_sink_len > 0, 0)) {
                int sink_cnt = cache->k_sink_len < page_cnt ? cache->k_sink_len : page_cnt;
                apply_raw_sink_idx28_avx512(&pq, cache->k_sink, sink_cnt, dst_p);
            }
            if (__builtin_expect(page_cnt < 64, 0)) {
                for (int t = page_cnt; t < 64; ++t) dst_p[t] = INT16_MIN;
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            score_k_tail_idx28_avx512(pq.q_raw_scaled_idx28, pq.q_mu_idx28,
                                      cache->k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                      page_cnt, dst_p);
        }
    }
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void qk_decode_tile_nf2_avx512(const lut_kv_cache_t * restrict cache,
                                      const prepared_q_t * restrict pq,
                                      int q_cnt,
                                      int16_t * restrict dst_tile,
                                      size_t q_stride) {
    const int total_pages  = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    const int full_k_pages = cache->num_full_k_pages;
    int16_t scores[GQA_TILE_MAX][64] __attribute__((aligned(64)));

    for (int p = 0; p < total_pages; ++p) {
        if (p + 2 < full_k_pages) prefetch_k_page_avx512(&cache->k_pages[p + 2]);
        int base_tok = p * LUT_KV_PAGE_TOKENS;
        int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                           ? (cache->l_kv - base_tok)
                           : LUT_KV_PAGE_TOKENS;
        if (p < full_k_pages) {
            int q = 0;
            for (; q + 4 <= q_cnt; q += 4) score_k_page64_4q_idx28_avx512(pq + q, &cache->k_pages[p], &scores[q]);
            if (q + 3 <= q_cnt) { score_k_page64_3q_idx28_avx512(pq + q, &cache->k_pages[p], &scores[q]); q += 3; }
            if (q + 2 <= q_cnt) { score_k_page64_2q_idx28_avx512(pq + q, &cache->k_pages[p], &scores[q]); q += 2; }
            if (q < q_cnt) {
                __m512i s0, s1;
                score_k_page64_1q_idx28_avx512(pq + q, &cache->k_pages[p], &s0, &s1);
                _mm512_store_si512((__m512i *)(scores[q] +  0), s0);
                _mm512_store_si512((__m512i *)(scores[q] + 32), s1);
            }
            if (__builtin_expect(p == 0 && cache->k_sink_len > 0, 0)) {
                int sink_cnt = cache->k_sink_len < page_cnt ? cache->k_sink_len : page_cnt;
                for (int qi = 0; qi < q_cnt; ++qi) apply_raw_sink_idx28_avx512(pq + qi, cache->k_sink, sink_cnt, scores[qi]);
            }
            if (__builtin_expect(page_cnt < 64, 0)) {
                for (int qi = 0; qi < q_cnt; ++qi) {
                    for (int t = page_cnt; t < 64; ++t) scores[qi][t] = INT16_MIN;
                }
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            for (int qi = 0; qi < q_cnt; ++qi) {
                score_k_tail_idx28_avx512(pq[qi].q_raw_scaled_idx28, pq[qi].q_mu_idx28,
                                          cache->k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                          page_cnt, scores[qi]);
            }
        }
        for (int qi = 0; qi < q_cnt; ++qi) {
            int16_t *dst_p = dst_tile + (size_t)qi * q_stride + (size_t)p * LUT_KV_PAGE_TOKENS;
            _mm512_storeu_si512((__m512i *)(dst_p +  0), _mm512_load_si512((const __m512i *)(scores[qi] +  0)));
            _mm512_storeu_si512((__m512i *)(dst_p + 32), _mm512_load_si512((const __m512i *)(scores[qi] + 32)));
        }
    }
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void qk_decode_tile_nf1_avx512(const lut_kv_cache_t * restrict cache,
                                      const prepared_q_t * restrict pq,
                                      int q_cnt,
                                      int16_t * restrict dst_tile,
                                      size_t q_stride) {
    const int total_pages  = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    const int full_k_pages = cache->num_full_k_pages;
    int16_t scores[GQA_TILE_MAX][64] __attribute__((aligned(64)));

    for (int p = 0; p < total_pages; ++p) {
        if (p + 2 < full_k_pages) prefetch_k_nf1_page_avx512(&cache->k_nf1_pages[p + 2]);
        int base_tok = p * LUT_KV_PAGE_TOKENS;
        int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                           ? (cache->l_kv - base_tok)
                           : LUT_KV_PAGE_TOKENS;
        if (p < full_k_pages) {
            int q = 0;
            for (; q + 4 <= q_cnt; q += 4) score_k_nf1_page64_4q_idx28_avx512(pq + q, &cache->k_nf1_pages[p], &scores[q]);
            if (q + 3 <= q_cnt) { score_k_nf1_page64_3q_idx28_avx512(pq + q, &cache->k_nf1_pages[p], &scores[q]); q += 3; }
            if (q + 2 <= q_cnt) { score_k_nf1_page64_2q_idx28_avx512(pq + q, &cache->k_nf1_pages[p], &scores[q]); q += 2; }
            if (q < q_cnt) {
                __m512i s0, s1;
                score_k_nf1_page64_1q_idx28_avx512(pq + q, &cache->k_nf1_pages[p], &s0, &s1);
                _mm512_store_si512((__m512i *)(scores[q] +  0), s0);
                _mm512_store_si512((__m512i *)(scores[q] + 32), s1);
            }
            if (__builtin_expect(p == 0 && cache->k_sink_len > 0, 0)) {
                int sink_cnt = cache->k_sink_len < page_cnt ? cache->k_sink_len : page_cnt;
                for (int qi = 0; qi < q_cnt; ++qi) apply_raw_sink_idx28_avx512(pq + qi, cache->k_sink, sink_cnt, scores[qi]);
            }
            if (__builtin_expect(page_cnt < 64, 0)) {
                for (int qi = 0; qi < q_cnt; ++qi) {
                    for (int t = page_cnt; t < 64; ++t) scores[qi][t] = INT16_MIN;
                }
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            for (int qi = 0; qi < q_cnt; ++qi) {
                score_k_tail_idx28_avx512(pq[qi].q_raw_scaled_idx28, pq[qi].q_mu_idx28,
                                          cache->k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                          page_cnt, scores[qi]);
            }
        }
        for (int qi = 0; qi < q_cnt; ++qi) {
            int16_t *dst_p = dst_tile + (size_t)qi * q_stride + (size_t)p * LUT_KV_PAGE_TOKENS;
            _mm512_storeu_si512((__m512i *)(dst_p +  0), _mm512_load_si512((const __m512i *)(scores[qi] +  0)));
            _mm512_storeu_si512((__m512i *)(dst_p + 32), _mm512_load_si512((const __m512i *)(scores[qi] + 32)));
        }
    }
}

LUT_KV_TARGET_AVX512
static int lut_kv_qk_decode_avx512_impl(const lut_kv_cache_t * restrict cache,
                                        const float * restrict q_in,
                                        int n_q,
                                        float scale,
                                        int16_t * restrict scores_idx28_out) {
    const int is_nf1 = (cache->k_bits == LUT_KV_K_BITS_NF1);
    if (n_q == 1) {
        if (is_nf1) qk_decode_1q_nf1_avx512(cache, q_in, scale, scores_idx28_out);
        else        qk_decode_1q_nf2_avx512(cache, q_in, scale, scores_idx28_out);
        _mm256_zeroupper();
        return 0;
    }

    const int total_pages = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    const size_t q_stride = (size_t)total_pages * (size_t)LUT_KV_PAGE_TOKENS;

    for (int q_base = 0; q_base < n_q; q_base += GQA_TILE_MAX) {
        int q_cnt = (n_q - q_base < GQA_TILE_MAX) ? (n_q - q_base) : GQA_TILE_MAX;
        if (q_cnt == 1) {
            int16_t *dst_q = scores_idx28_out + (size_t)q_base * q_stride;
            if (is_nf1) qk_decode_1q_nf1_avx512(cache, q_in + (size_t)q_base * LUT_KV_D_HEAD, scale, dst_q);
            else        qk_decode_1q_nf2_avx512(cache, q_in + (size_t)q_base * LUT_KV_D_HEAD, scale, dst_q);
        } else {
            prepared_q_t pq[GQA_TILE_MAX];
            for (int q = 0; q < q_cnt; ++q) {
                if (prepare_query_lut(cache, q_in + (size_t)(q_base + q) * LUT_KV_D_HEAD, scale, &pq[q])) return -1;
            }
            int16_t *dst_tile = scores_idx28_out + (size_t)q_base * q_stride;
            if (is_nf1) qk_decode_tile_nf1_avx512(cache, pq, q_cnt, dst_tile, q_stride);
            else        qk_decode_tile_nf2_avx512(cache, pq, q_cnt, dst_tile, q_stride);
        }
    }
    _mm256_zeroupper();
    return 0;
}

LUT_KV_TARGET_AVX512
static void decode_query_paged_full_idx28_avx512(const lut_k_page64_t * restrict k_pool,
                                                 const lut_v_page64_t * restrict v_pool,
                                                 const int32_t * restrict page_table,
                                                 const float * restrict k_sink,
                                                 int k_sink_len,
                                                 const lut_kv_prepared_q_t * restrict pq,
                                                 int p_start,
                                                 int p_end,
                                                 int total_tokens,
                                                 int32_t tau_idx28,
                                                 lut_kv_partial_t * restrict part,
                                                 lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    int     has_max     = 0;
    int16_t row_max_i16 = 0;
    partial_init_idx28_state(part, &has_max, &row_max_i16);
    float   denominator = part->denominator;

    __m512 f0 = _mm512_load_ps(part->acc +   0), f1 = _mm512_load_ps(part->acc +  16);
    __m512 f2 = _mm512_load_ps(part->acc +  32), f3 = _mm512_load_ps(part->acc +  48);
    __m512 f4 = _mm512_load_ps(part->acc +  64), f5 = _mm512_load_ps(part->acc +  80);
    __m512 f6 = _mm512_load_ps(part->acc +  96), f7 = _mm512_load_ps(part->acc + 112);

    const int is_exact = (tau_idx28 <= -1000000);
    for (int p = p_start; p < p_end; ++p) {
        int page_cnt = 64;
        if (total_tokens > 0 && total_tokens - 64 * p < page_cnt) {
            page_cnt = total_tokens - 64 * p;
        }
        if (page_cnt <= 0) break;

        if (p + 2 < p_end) {
            int pf_p = page_table ? (int)page_table[p + 2] : (p + 2);
            prefetch_k_page_avx512(&k_pool[pf_p]);
        }
        if (is_exact && p + 1 < p_end) {
            int pf_v = page_table ? (int)page_table[p + 1] : (p + 1);
            prefetch_v_page_avx512(&v_pool[pf_v]);
        }

        int phys_p = page_table ? (int)page_table[p] : p;
        __m512i sub0_i16, sub1_i16;
        score_k_page64_1q_idx28_avx512(pq, &k_pool[phys_p], &sub0_i16, &sub1_i16);
        if (__builtin_expect(p == 0 && k_sink != NULL && k_sink_len > 0, 0)) {
            int sink_cnt = k_sink_len < page_cnt ? k_sink_len : page_cnt;
            int16_t s0_buf[32] __attribute__((aligned(64)));
            _mm512_store_si512((__m512i *)s0_buf, sub0_i16);
            apply_raw_sink_idx28_avx512(pq, k_sink, sink_cnt, s0_buf);
            sub0_i16 = _mm512_load_si512((const __m512i *)s0_buf);
        }

        eval_page_softp_pv_idx28_avx512(
            sub0_i16, sub1_i16, page_cnt, &v_pool[phys_p], tau_idx28,
            lut_lo, lut_hi, v_s8_lut, v_0f,
            &has_max, &row_max_i16, &denominator,
            &f0, &f1, &f2, &f3, &f4, &f5, &f6, &f7, prof);
    }

    _mm512_store_ps(part->acc +   0, f0); _mm512_store_ps(part->acc +  16, f1);
    _mm512_store_ps(part->acc +  32, f2); _mm512_store_ps(part->acc +  48, f3);
    _mm512_store_ps(part->acc +  64, f4); _mm512_store_ps(part->acc +  80, f5);
    _mm512_store_ps(part->acc +  96, f6); _mm512_store_ps(part->acc + 112, f7);
    part->row_max     = has_max ? ((float)row_max_i16 * (1.0f / 28.0f)) : -INFINITY;
    part->denominator = denominator;
}

LUT_KV_TARGET_AVX512
static void decode_paged_full_avx512_impl(const lut_k_page64_t * restrict k_pool,
                                          const lut_v_page64_t * restrict v_pool,
                                          const int32_t * restrict page_table,
                                          const float * restrict k_sink,
                                          int k_sink_len,
                                          const lut_kv_prepared_q_t * restrict pq_arr,
                                          int n_q,
                                          int p_start,
                                          int p_end,
                                          int total_tokens,
                                          float tau_log2,
                                          lut_kv_partial_t * restrict parts,
                                          lut_kv_profile_t * restrict prof) {
    int32_t tau_idx28 = blasst_tau_to_idx28(tau_log2);

    if (n_q == 1) {
        decode_query_paged_full_idx28_avx512(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                             &pq_arr[0], p_start, p_end, total_tokens,
                                             tau_idx28, &parts[0], prof);
        _mm256_zeroupper();
        return;
    }

    if (n_q <= GQA_TILE_MAX) {
        int     has_max[GQA_TILE_MAX];
        int16_t row_max[GQA_TILE_MAX];
        float   denom[GQA_TILE_MAX];
        float  *acc_ptrs[GQA_TILE_MAX];
        for (int q = 0; q < n_q; ++q) {
            partial_init_idx28_state(&parts[q], &has_max[q], &row_max[q]);
            denom[q]    = parts[q].denominator;
            acc_ptrs[q] = parts[q].acc;
        }
        decode_multiq_page_range_idx28_avx512(
            k_pool, v_pool, page_table, k_sink, k_sink_len, NULL,
            p_end, total_tokens,
            pq_arr, n_q, p_start, p_end, tau_idx28,
            has_max, row_max, denom, acc_ptrs, prof);
        for (int q = 0; q < n_q; ++q) {
            parts[q].row_max     = has_max[q] ? ((float)row_max[q] * (1.0f / 28.0f)) : -INFINITY;
            parts[q].denominator = denom[q];
        }
        _mm256_zeroupper();
        return;
    }

    for (int l2p = p_start; l2p < p_end; l2p += 32) {
        int l2_end = (p_end - l2p < 32) ? p_end : (l2p + 32);
        for (int q_base = 0; q_base < n_q; q_base += GQA_TILE_MAX) {
            int q_cnt = (n_q - q_base < GQA_TILE_MAX) ? (n_q - q_base) : GQA_TILE_MAX;
            if (q_cnt == 1) {
                decode_query_paged_full_idx28_avx512(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                                     &pq_arr[q_base], l2p, l2_end, total_tokens,
                                                     tau_idx28, &parts[q_base], prof);
            } else {
                int     has_max[GQA_TILE_MAX];
                int16_t row_max[GQA_TILE_MAX];
                float   denom[GQA_TILE_MAX];
                float  *acc_ptrs[GQA_TILE_MAX];
                for (int q = 0; q < q_cnt; ++q) {
                    partial_init_idx28_state(&parts[q_base + q], &has_max[q], &row_max[q]);
                    denom[q]    = parts[q_base + q].denominator;
                    acc_ptrs[q] = parts[q_base + q].acc;
                }
                decode_multiq_page_range_idx28_avx512(
                    k_pool, v_pool, page_table, k_sink, k_sink_len, NULL,
                    p_end, total_tokens,
                    &pq_arr[q_base], q_cnt, l2p, l2_end, tau_idx28,
                    has_max, row_max, denom, acc_ptrs, prof);
                for (int q = 0; q < q_cnt; ++q) {
                    parts[q_base + q].row_max     = has_max[q] ? ((float)row_max[q] * (1.0f / 28.0f)) : -INFINITY;
                    parts[q_base + q].denominator = denom[q];
                }
            }
        }
    }
    _mm256_zeroupper();
}

LUT_KV_TARGET_AVX512
static void decode_query_paged_full_nf1_idx28_avx512(const lut_k_nf1_page64_t * restrict k_pool,
                                                     const lut_v_page64_t * restrict v_pool,
                                                     const int32_t * restrict page_table,
                                                     const float * restrict k_sink,
                                                     int k_sink_len,
                                                     const lut_kv_prepared_q_t * restrict pq,
                                                     int p_start,
                                                     int p_end,
                                                     int total_tokens,
                                                     int32_t tau_idx28,
                                                     lut_kv_partial_t * restrict part,
                                                     lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    int     has_max     = 0;
    int16_t row_max_i16 = 0;
    partial_init_idx28_state(part, &has_max, &row_max_i16);
    float   denominator = part->denominator;

    __m512 f0 = _mm512_load_ps(part->acc +   0), f1 = _mm512_load_ps(part->acc +  16);
    __m512 f2 = _mm512_load_ps(part->acc +  32), f3 = _mm512_load_ps(part->acc +  48);
    __m512 f4 = _mm512_load_ps(part->acc +  64), f5 = _mm512_load_ps(part->acc +  80);
    __m512 f6 = _mm512_load_ps(part->acc +  96), f7 = _mm512_load_ps(part->acc + 112);

    const int is_exact = (tau_idx28 <= -1000000);
    for (int p = p_start; p < p_end; ++p) {
        int page_cnt = 64;
        if (total_tokens > 0 && total_tokens - 64 * p < page_cnt) {
            page_cnt = total_tokens - 64 * p;
        }
        if (page_cnt <= 0) break;

        if (p + 2 < p_end) {
            int pf_p = page_table ? (int)page_table[p + 2] : (p + 2);
            prefetch_k_nf1_page_avx512(&k_pool[pf_p]);
        }
        if (is_exact && p + 1 < p_end) {
            int pf_v = page_table ? (int)page_table[p + 1] : (p + 1);
            prefetch_v_page_avx512(&v_pool[pf_v]);
        }

        int phys_p = page_table ? (int)page_table[p] : p;
        __m512i sub0_i16, sub1_i16;
        score_k_nf1_page64_1q_idx28_avx512(pq, &k_pool[phys_p], &sub0_i16, &sub1_i16);
        if (__builtin_expect(p == 0 && k_sink != NULL && k_sink_len > 0, 0)) {
            int sink_cnt = k_sink_len < page_cnt ? k_sink_len : page_cnt;
            int16_t s0_buf[32] __attribute__((aligned(64)));
            _mm512_store_si512((__m512i *)s0_buf, sub0_i16);
            apply_raw_sink_idx28_avx512(pq, k_sink, sink_cnt, s0_buf);
            sub0_i16 = _mm512_load_si512((const __m512i *)s0_buf);
        }

        eval_page_softp_pv_idx28_avx512(
            sub0_i16, sub1_i16, page_cnt, &v_pool[phys_p], tau_idx28,
            lut_lo, lut_hi, v_s8_lut, v_0f,
            &has_max, &row_max_i16, &denominator,
            &f0, &f1, &f2, &f3, &f4, &f5, &f6, &f7, prof);
    }

    _mm512_store_ps(part->acc +   0, f0); _mm512_store_ps(part->acc +  16, f1);
    _mm512_store_ps(part->acc +  32, f2); _mm512_store_ps(part->acc +  48, f3);
    _mm512_store_ps(part->acc +  64, f4); _mm512_store_ps(part->acc +  80, f5);
    _mm512_store_ps(part->acc +  96, f6); _mm512_store_ps(part->acc + 112, f7);
    part->row_max     = has_max ? ((float)row_max_i16 * (1.0f / 28.0f)) : -INFINITY;
    part->denominator = denominator;
}

LUT_KV_TARGET_AVX512
static void decode_paged_full_nf1_avx512_impl(const lut_k_nf1_page64_t * restrict k_pool,
                                              const lut_v_page64_t * restrict v_pool,
                                              const int32_t * restrict page_table,
                                              const float * restrict k_sink,
                                              int k_sink_len,
                                              const lut_kv_prepared_q_t * restrict pq_arr,
                                              int n_q,
                                              int p_start,
                                              int p_end,
                                              int total_tokens,
                                              float tau_log2,
                                              lut_kv_partial_t * restrict parts,
                                              lut_kv_profile_t * restrict prof) {
    int32_t tau_idx28 = blasst_tau_to_idx28(tau_log2);

    if (n_q == 1) {
        decode_query_paged_full_nf1_idx28_avx512(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                                 &pq_arr[0], p_start, p_end, total_tokens,
                                                 tau_idx28, &parts[0], prof);
        _mm256_zeroupper();
        return;
    }

    if (n_q <= GQA_TILE_MAX) {
        int     has_max[GQA_TILE_MAX];
        int16_t row_max[GQA_TILE_MAX];
        float   denom[GQA_TILE_MAX];
        float  *acc_ptrs[GQA_TILE_MAX];
        for (int q = 0; q < n_q; ++q) {
            partial_init_idx28_state(&parts[q], &has_max[q], &row_max[q]);
            denom[q]    = parts[q].denominator;
            acc_ptrs[q] = parts[q].acc;
        }
        decode_multiq_page_range_nf1_idx28_avx512(
            k_pool, v_pool, page_table, k_sink, k_sink_len, NULL,
            p_end, total_tokens,
            pq_arr, n_q, p_start, p_end, tau_idx28,
            has_max, row_max, denom, acc_ptrs, prof);
        for (int q = 0; q < n_q; ++q) {
            parts[q].row_max     = has_max[q] ? ((float)row_max[q] * (1.0f / 28.0f)) : -INFINITY;
            parts[q].denominator = denom[q];
        }
        _mm256_zeroupper();
        return;
    }

    for (int l2p = p_start; l2p < p_end; l2p += 32) {
        int l2_end = (p_end - l2p < 32) ? p_end : (l2p + 32);
        for (int q_base = 0; q_base < n_q; q_base += GQA_TILE_MAX) {
            int q_cnt = (n_q - q_base < GQA_TILE_MAX) ? (n_q - q_base) : GQA_TILE_MAX;
            if (q_cnt == 1) {
                decode_query_paged_full_nf1_idx28_avx512(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                                         &pq_arr[q_base], l2p, l2_end, total_tokens,
                                                         tau_idx28, &parts[q_base], prof);
            } else {
                int     has_max[GQA_TILE_MAX];
                int16_t row_max[GQA_TILE_MAX];
                float   denom[GQA_TILE_MAX];
                float  *acc_ptrs[GQA_TILE_MAX];
                for (int q = 0; q < q_cnt; ++q) {
                    partial_init_idx28_state(&parts[q_base + q], &has_max[q], &row_max[q]);
                    denom[q]    = parts[q_base + q].denominator;
                    acc_ptrs[q] = parts[q_base + q].acc;
                }
                decode_multiq_page_range_nf1_idx28_avx512(
                    k_pool, v_pool, page_table, k_sink, k_sink_len, NULL,
                    p_end, total_tokens,
                    &pq_arr[q_base], q_cnt, l2p, l2_end, tau_idx28,
                    has_max, row_max, denom, acc_ptrs, prof);
                for (int q = 0; q < q_cnt; ++q) {
                    parts[q_base + q].row_max     = has_max[q] ? ((float)row_max[q] * (1.0f / 28.0f)) : -INFINITY;
                    parts[q_base + q].denominator = denom[q];
                }
            }
        }
    }
    _mm256_zeroupper();
}

LUT_KV_TARGET_AVX512
static void attend_raw_tail_avx512_impl(const float * restrict k_tail_raw,
                                        const float * restrict v_tail_raw,
                                        int tail_len,
                                        const lut_kv_prepared_q_t * restrict pq_arr,
                                        int n_q,
                                        lut_kv_partial_t * restrict parts) {
    for (int qi = 0; qi < n_q; ++qi) {
        const float *qp = pq_arr[qi].q_raw_scaled;
        const float q_mu = pq_arr[qi].q_mu_log2;
        __m512 q0 = _mm512_load_ps(qp +   0), q1 = _mm512_load_ps(qp +  16);
        __m512 q2 = _mm512_load_ps(qp +  32), q3 = _mm512_load_ps(qp +  48);
        __m512 q4 = _mm512_load_ps(qp +  64), q5 = _mm512_load_ps(qp +  80);
        __m512 q6 = _mm512_load_ps(qp +  96), q7 = _mm512_load_ps(qp + 112);

        float scores[LUT_KV_DEFAULT_RESIDUAL_K];
        float tail_max = -INFINITY;
        for (int t = 0; t < tail_len; ++t) {
            const float *kr = k_tail_raw + (size_t)t * LUT_KV_D_HEAD;
            __m512 a0 = _mm512_mul_ps(q0, _mm512_loadu_ps(kr +   0));
            __m512 a1 = _mm512_mul_ps(q1, _mm512_loadu_ps(kr +  16));
            __m512 a2 = _mm512_mul_ps(q2, _mm512_loadu_ps(kr +  32));
            __m512 a3 = _mm512_mul_ps(q3, _mm512_loadu_ps(kr +  48));
            a0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr +  64), a0);
            a1 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(kr +  80), a1);
            a2 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(kr +  96), a2);
            a3 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(kr + 112), a3);
            float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3))) - q_mu;
            scores[t] = s;
            if (s > tail_max) tail_max = s;
        }

        lut_kv_partial_t *part = &parts[qi];
        __m512 f0 = _mm512_load_ps(part->acc +   0), f1 = _mm512_load_ps(part->acc +  16);
        __m512 f2 = _mm512_load_ps(part->acc +  32), f3 = _mm512_load_ps(part->acc +  48);
        __m512 f4 = _mm512_load_ps(part->acc +  64), f5 = _mm512_load_ps(part->acc +  80);
        __m512 f6 = _mm512_load_ps(part->acc +  96), f7 = _mm512_load_ps(part->acc + 112);

        float row_max = part->row_max;
        float denom   = part->denominator;
        if (!(row_max > -INFINITY)) {
            row_max = tail_max;
        } else if (tail_max > row_max) {
            float alpha = exp2f(row_max - tail_max);
            denom *= alpha;
            __m512 va = _mm512_set1_ps(alpha);
            f0 = _mm512_mul_ps(f0, va); f1 = _mm512_mul_ps(f1, va);
            f2 = _mm512_mul_ps(f2, va); f3 = _mm512_mul_ps(f3, va);
            f4 = _mm512_mul_ps(f4, va); f5 = _mm512_mul_ps(f5, va);
            f6 = _mm512_mul_ps(f6, va); f7 = _mm512_mul_ps(f7, va);
            row_max = tail_max;
        }

        for (int t = 0; t < tail_len; ++t) {
            float w = exp2f(scores[t] - row_max);
            denom += w;
            __m512 vw = _mm512_set1_ps(w);
            const float *vr = v_tail_raw + (size_t)t * LUT_KV_D_HEAD;
            f0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +   0), f0);
            f1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  16), f1);
            f2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  32), f2);
            f3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  48), f3);
            f4 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  64), f4);
            f5 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  80), f5);
            f6 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  96), f6);
            f7 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr + 112), f7);
        }

        _mm512_store_ps(part->acc +   0, f0); _mm512_store_ps(part->acc +  16, f1);
        _mm512_store_ps(part->acc +  32, f2); _mm512_store_ps(part->acc +  48, f3);
        _mm512_store_ps(part->acc +  64, f4); _mm512_store_ps(part->acc +  80, f5);
        _mm512_store_ps(part->acc +  96, f6); _mm512_store_ps(part->acc + 112, f7);
        part->row_max     = row_max;
        part->denominator = denom;
    }
    _mm256_zeroupper();
}
