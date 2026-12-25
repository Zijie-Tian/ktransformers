/* Ice Lake-SP AVX-512 calibration, register-resident FWHT-128, NF2-RMS K-pack,
 * OCP MXFP4 V-pack, and vectorized query LUT preparation.
 */

/* Precomputed deterministic {-1, +1}^128 Hadamard sign vector (seed 314159 + 128). */
static const float k_had_sign128_f32[LUT_KV_D_HEAD] __attribute__((aligned(64))) = {
    -1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f, -1.0f, -1.0f, -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f,
    -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, -1.0f, -1.0f, +1.0f, +1.0f, -1.0f, -1.0f, -1.0f, -1.0f, +1.0f,
    -1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, -1.0f, -1.0f, +1.0f,
    +1.0f, -1.0f, +1.0f, +1.0f, +1.0f, +1.0f, -1.0f, -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, +1.0f,
    +1.0f, +1.0f, -1.0f, +1.0f, +1.0f, +1.0f, +1.0f, +1.0f, -1.0f, -1.0f, -1.0f, +1.0f, -1.0f, -1.0f, -1.0f, +1.0f,
    -1.0f, -1.0f, +1.0f, +1.0f, +1.0f, -1.0f, -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f, +1.0f, -1.0f,
    -1.0f, -1.0f, +1.0f, +1.0f, +1.0f, -1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, -1.0f,
    -1.0f, +1.0f, +1.0f, +1.0f, +1.0f, -1.0f, -1.0f, -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f, -1.0f
};

static const uint8_t k_transpose_4x16_idx[64] __attribute__((aligned(64))) = {
     0, 16, 32, 48,  1, 17, 33, 49,  2, 18, 34, 50,  3, 19, 35, 51,
     4, 20, 36, 52,  5, 21, 37, 53,  6, 22, 38, 54,  7, 23, 39, 55,
     8, 24, 40, 56,  9, 25, 41, 57, 10, 26, 42, 58, 11, 27, 43, 59,
    12, 28, 44, 60, 13, 29, 45, 61, 14, 30, 46, 62, 15, 31, 47, 63
};

LUT_KV_TARGET_AVX512
static int calibrate_mu_sigma_k_avx512(const float * restrict k_calib,
                                       int start_t,
                                       int n_k_tokens,
                                       float mu_k_out[LUT_KV_D_HEAD],
                                       float sigma_k_out[LUT_KV_D_HEAD]) {
    const int count = n_k_tokens - start_t;
    const __m512 v_inf = _mm512_set1_ps(INFINITY);
    __mmask16 bad_mask = 0;

    __m512d s0  = _mm512_setzero_pd(), s1  = _mm512_setzero_pd();
    __m512d s2  = _mm512_setzero_pd(), s3  = _mm512_setzero_pd();
    __m512d s4  = _mm512_setzero_pd(), s5  = _mm512_setzero_pd();
    __m512d s6  = _mm512_setzero_pd(), s7  = _mm512_setzero_pd();
    __m512d s8  = _mm512_setzero_pd(), s9  = _mm512_setzero_pd();
    __m512d s10 = _mm512_setzero_pd(), s11 = _mm512_setzero_pd();
    __m512d s12 = _mm512_setzero_pd(), s13 = _mm512_setzero_pd();
    __m512d s14 = _mm512_setzero_pd(), s15 = _mm512_setzero_pd();

    for (int t = start_t; t < n_k_tokens; ++t) {
        const float *row = k_calib + (size_t)t * LUT_KV_D_HEAD;
        for (int g = 0; g < LUT_KV_D_HEAD; g += 16) {
            __m512 v = _mm512_loadu_ps(row + g);
            bad_mask |= _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q) |
                        _mm512_cmp_ps_mask(_mm512_abs_ps(v), v_inf, _CMP_GE_OQ);
        }
        s0  = _mm512_add_pd(s0,  _mm512_cvtps_pd(_mm256_loadu_ps(row +   0)));
        s1  = _mm512_add_pd(s1,  _mm512_cvtps_pd(_mm256_loadu_ps(row +   8)));
        s2  = _mm512_add_pd(s2,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  16)));
        s3  = _mm512_add_pd(s3,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  24)));
        s4  = _mm512_add_pd(s4,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  32)));
        s5  = _mm512_add_pd(s5,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  40)));
        s6  = _mm512_add_pd(s6,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  48)));
        s7  = _mm512_add_pd(s7,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  56)));
        s8  = _mm512_add_pd(s8,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  64)));
        s9  = _mm512_add_pd(s9,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  72)));
        s10 = _mm512_add_pd(s10, _mm512_cvtps_pd(_mm256_loadu_ps(row +  80)));
        s11 = _mm512_add_pd(s11, _mm512_cvtps_pd(_mm256_loadu_ps(row +  88)));
        s12 = _mm512_add_pd(s12, _mm512_cvtps_pd(_mm256_loadu_ps(row +  96)));
        s13 = _mm512_add_pd(s13, _mm512_cvtps_pd(_mm256_loadu_ps(row + 104)));
        s14 = _mm512_add_pd(s14, _mm512_cvtps_pd(_mm256_loadu_ps(row + 112)));
        s15 = _mm512_add_pd(s15, _mm512_cvtps_pd(_mm256_loadu_ps(row + 120)));
    }
    if (bad_mask) {
        _mm256_zeroupper();
        return -1;
    }

    const __m512d v_inv_k = _mm512_set1_pd(1.0 / (double)count);
    _mm256_storeu_ps(mu_k_out +   0, _mm512_cvtpd_ps(_mm512_mul_pd(s0,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +   8, _mm512_cvtpd_ps(_mm512_mul_pd(s1,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  16, _mm512_cvtpd_ps(_mm512_mul_pd(s2,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  24, _mm512_cvtpd_ps(_mm512_mul_pd(s3,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  32, _mm512_cvtpd_ps(_mm512_mul_pd(s4,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  40, _mm512_cvtpd_ps(_mm512_mul_pd(s5,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  48, _mm512_cvtpd_ps(_mm512_mul_pd(s6,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  56, _mm512_cvtpd_ps(_mm512_mul_pd(s7,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  64, _mm512_cvtpd_ps(_mm512_mul_pd(s8,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  72, _mm512_cvtpd_ps(_mm512_mul_pd(s9,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  80, _mm512_cvtpd_ps(_mm512_mul_pd(s10, v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  88, _mm512_cvtpd_ps(_mm512_mul_pd(s11, v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  96, _mm512_cvtpd_ps(_mm512_mul_pd(s12, v_inv_k)));
    _mm256_storeu_ps(mu_k_out + 104, _mm512_cvtpd_ps(_mm512_mul_pd(s13, v_inv_k)));
    _mm256_storeu_ps(mu_k_out + 112, _mm512_cvtpd_ps(_mm512_mul_pd(s14, v_inv_k)));
    _mm256_storeu_ps(mu_k_out + 120, _mm512_cvtpd_ps(_mm512_mul_pd(s15, v_inv_k)));

    /* Pass 2: numerically stable FP64 centered variance `sum_t (k[t, j] - mu_k[j])^2`. */
    const __m512d m0  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +   0));
    const __m512d m1  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +   8));
    const __m512d m2  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  16));
    const __m512d m3  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  24));
    const __m512d m4  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  32));
    const __m512d m5  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  40));
    const __m512d m6  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  48));
    const __m512d m7  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  56));
    const __m512d m8  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  64));
    const __m512d m9  = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  72));
    const __m512d m10 = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  80));
    const __m512d m11 = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  88));
    const __m512d m12 = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out +  96));
    const __m512d m13 = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out + 104));
    const __m512d m14 = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out + 112));
    const __m512d m15 = _mm512_cvtps_pd(_mm256_loadu_ps(mu_k_out + 120));

    __m512d v0  = _mm512_setzero_pd(), v1  = _mm512_setzero_pd();
    __m512d v2  = _mm512_setzero_pd(), v3  = _mm512_setzero_pd();
    __m512d v4  = _mm512_setzero_pd(), v5  = _mm512_setzero_pd();
    __m512d v6  = _mm512_setzero_pd(), v7  = _mm512_setzero_pd();
    __m512d v8  = _mm512_setzero_pd(), v9  = _mm512_setzero_pd();
    __m512d v10 = _mm512_setzero_pd(), v11 = _mm512_setzero_pd();
    __m512d v12 = _mm512_setzero_pd(), v13 = _mm512_setzero_pd();
    __m512d v14 = _mm512_setzero_pd(), v15 = _mm512_setzero_pd();

    for (int t = start_t; t < n_k_tokens; ++t) {
        const float *row = k_calib + (size_t)t * LUT_KV_D_HEAD;
        __m512d d;
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +   0)), m0);  v0  = _mm512_fmadd_pd(d, d, v0);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +   8)), m1);  v1  = _mm512_fmadd_pd(d, d, v1);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  16)), m2);  v2  = _mm512_fmadd_pd(d, d, v2);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  24)), m3);  v3  = _mm512_fmadd_pd(d, d, v3);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  32)), m4);  v4  = _mm512_fmadd_pd(d, d, v4);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  40)), m5);  v5  = _mm512_fmadd_pd(d, d, v5);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  48)), m6);  v6  = _mm512_fmadd_pd(d, d, v6);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  56)), m7);  v7  = _mm512_fmadd_pd(d, d, v7);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  64)), m8);  v8  = _mm512_fmadd_pd(d, d, v8);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  72)), m9);  v9  = _mm512_fmadd_pd(d, d, v9);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  80)), m10); v10 = _mm512_fmadd_pd(d, d, v10);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  88)), m11); v11 = _mm512_fmadd_pd(d, d, v11);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row +  96)), m12); v12 = _mm512_fmadd_pd(d, d, v12);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row + 104)), m13); v13 = _mm512_fmadd_pd(d, d, v13);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row + 112)), m14); v14 = _mm512_fmadd_pd(d, d, v14);
        d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(row + 120)), m15); v15 = _mm512_fmadd_pd(d, d, v15);
    }

    _mm256_storeu_ps(sigma_k_out +   0, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v0,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +   8, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v1,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  16, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v2,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  24, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v3,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  32, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v4,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  40, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v5,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  48, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v6,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  56, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v7,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  64, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v8,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  72, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v9,  v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  80, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v10, v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  88, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v11, v_inv_k))));
    _mm256_storeu_ps(sigma_k_out +  96, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v12, v_inv_k))));
    _mm256_storeu_ps(sigma_k_out + 104, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v13, v_inv_k))));
    _mm256_storeu_ps(sigma_k_out + 112, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v14, v_inv_k))));
    _mm256_storeu_ps(sigma_k_out + 120, _mm512_cvtpd_ps(_mm512_sqrt_pd(_mm512_mul_pd(v15, v_inv_k))));
    _mm256_zeroupper();
    return 0;
}

/* 100% Register-resident 128-point normalized Sylvester FWHT across 8 ZMM registers
 * (`len = 1, 2, 4, 8` intra-register shuffles + `len = 16, 32, 64` cross-ZMM butterflies).
 * Zero stack round-trips; IEEE-754 bit-identical to the scalar butterfly order.
 */
LUT_KV_ALWAYS_INLINE
void fwht128_regs_avx512(__m512 *r0, __m512 *r1, __m512 *r2, __m512 *r3,
                         __m512 *r4, __m512 *r5, __m512 *r6, __m512 *r7) {
    const int sbit = (int)0x80000000u;
    const __m512 v_s1 = _mm512_castsi512_ps(_mm512_setr_epi32(
        0, sbit, 0, sbit, 0, sbit, 0, sbit, 0, sbit, 0, sbit, 0, sbit, 0, sbit));
    const __m512 v_s2 = _mm512_castsi512_ps(_mm512_setr_epi32(
        0, 0, sbit, sbit, 0, 0, sbit, sbit, 0, 0, sbit, sbit, 0, 0, sbit, sbit));
    const __m512 v_s4 = _mm512_castsi512_ps(_mm512_setr_epi32(
        0, 0, 0, 0, sbit, sbit, sbit, sbit, 0, 0, 0, 0, sbit, sbit, sbit, sbit));
    const __m512 v_s8 = _mm512_castsi512_ps(_mm512_setr_epi32(
        0, 0, 0, 0, 0, 0, 0, 0, sbit, sbit, sbit, sbit, sbit, sbit, sbit, sbit));

    #define FWHT16_ZMM(x) do { \
        (x) = _mm512_add_ps(_mm512_permute_ps((x), 0xB1), _mm512_xor_ps((x), v_s1)); \
        (x) = _mm512_add_ps(_mm512_permute_ps((x), 0x4E), _mm512_xor_ps((x), v_s2)); \
        (x) = _mm512_add_ps(_mm512_shuffle_f32x4((x), (x), 0xB1), _mm512_xor_ps((x), v_s4)); \
        (x) = _mm512_add_ps(_mm512_shuffle_f32x4((x), (x), 0x4E), _mm512_xor_ps((x), v_s8)); \
    } while (0)

    __m512 x0 = *r0, x1 = *r1, x2 = *r2, x3 = *r3;
    __m512 x4 = *r4, x5 = *r5, x6 = *r6, x7 = *r7;
    FWHT16_ZMM(x0); FWHT16_ZMM(x1); FWHT16_ZMM(x2); FWHT16_ZMM(x3);
    FWHT16_ZMM(x4); FWHT16_ZMM(x5); FWHT16_ZMM(x6); FWHT16_ZMM(x7);
    #undef FWHT16_ZMM

    /* len = 16 */
    __m512 t0 = _mm512_add_ps(x0, x1), t1 = _mm512_sub_ps(x0, x1);
    __m512 t2 = _mm512_add_ps(x2, x3), t3 = _mm512_sub_ps(x2, x3);
    __m512 t4 = _mm512_add_ps(x4, x5), t5 = _mm512_sub_ps(x4, x5);
    __m512 t6 = _mm512_add_ps(x6, x7), t7 = _mm512_sub_ps(x6, x7);
    /* len = 32 */
    x0 = _mm512_add_ps(t0, t2); x2 = _mm512_sub_ps(t0, t2);
    x1 = _mm512_add_ps(t1, t3); x3 = _mm512_sub_ps(t1, t3);
    x4 = _mm512_add_ps(t4, t6); x6 = _mm512_sub_ps(t4, t6);
    x5 = _mm512_add_ps(t5, t7); x7 = _mm512_sub_ps(t5, t7);
    /* len = 64 + normalize by 1/sqrt(128) */
    const __m512 v_inv = _mm512_set1_ps(0.08838834764831844f);
    *r0 = _mm512_mul_ps(_mm512_add_ps(x0, x4), v_inv);
    *r1 = _mm512_mul_ps(_mm512_add_ps(x1, x5), v_inv);
    *r2 = _mm512_mul_ps(_mm512_add_ps(x2, x6), v_inv);
    *r3 = _mm512_mul_ps(_mm512_add_ps(x3, x7), v_inv);
    *r4 = _mm512_mul_ps(_mm512_sub_ps(x0, x4), v_inv);
    *r5 = _mm512_mul_ps(_mm512_sub_ps(x1, x5), v_inv);
    *r6 = _mm512_mul_ps(_mm512_sub_ps(x2, x6), v_inv);
    *r7 = _mm512_mul_ps(_mm512_sub_ps(x3, x7), v_inv);
}

LUT_KV_ALWAYS_INLINE
float sumsq32_tree_avx512(__m512 lo, __m512 hi) {
    __m512 sq16 = _mm512_fmadd_ps(lo, lo, _mm512_mul_ps(hi, hi));
    __m256 sq8  = _mm256_add_ps(_mm512_castps512_ps256(sq16), _mm512_extractf32x8_ps(sq16, 1));
    __m128 v4   = _mm_add_ps(_mm256_castps256_ps128(sq8), _mm256_extractf128_ps(sq8, 1));
    __m128 v2   = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
    return _mm_cvtss_f32(_mm_add_ss(v2, _mm_movehdup_ps(v2)));
}

LUT_KV_ALWAYS_INLINE
float dot32_tree_avx512(__m512 lo, __m512 lv_lo, __m512 hi, __m512 lv_hi) {
    __m512 d16 = _mm512_fmadd_ps(lo, lv_lo, _mm512_mul_ps(hi, lv_hi));
    __m256 d8  = _mm256_add_ps(_mm512_castps512_ps256(d16), _mm512_extractf32x8_ps(d16, 1));
    __m128 v4  = _mm_add_ps(_mm256_castps256_ps128(d8), _mm256_extractf128_ps(d8, 1));
    __m128 v2  = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
    return _mm_cvtss_f32(_mm_add_ss(v2, _mm_movehdup_ps(v2)));
}

LUT_KV_ALWAYS_INLINE
float sumabs32_tree_avx512(__m512 lo, __m512 hi) {
    __m512 a16 = _mm512_add_ps(_mm512_abs_ps(lo), _mm512_abs_ps(hi));
    __m256 a8  = _mm256_add_ps(_mm512_castps512_ps256(a16), _mm512_extractf32x8_ps(a16, 1));
    __m128 v4  = _mm_add_ps(_mm256_castps256_ps128(a8), _mm256_extractf128_ps(a8, 1));
    __m128 v2  = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
    return _mm_cvtss_f32(_mm_add_ss(v2, _mm_movehdup_ps(v2)));
}

LUT_KV_ALWAYS_INLINE
void pack_nf2_k_group_regs_avx512(__m512 lo, __m512 hi,
                                  float sq_sum, float sigma,
                                  int b, int t, int byte_slot,
                                  lut_k_page64_t * restrict dst,
                                  __m512 v_zero, __m512i v_one32, __m256i v_magic,
                                  __m512 v_nf2_levels) {
    if (__builtin_expect(!(sq_sum > 0.0f), 0)) {
        dst->half_scales[b][t] = 0u;
        for (int sg = 0; sg < 8; ++sg) dst->codes[b][sg][byte_slot] = 0u;
        return;
    }

    float thr = LUT_KV_NF2_TAU_POS * sigma;
    __m512 v_pos_thr = _mm512_set1_ps(thr);
    __m512 v_neg_thr = _mm512_set1_ps(-thr);

    __m512i c_lo = _mm512_setzero_si512();
    c_lo = _mm512_mask_add_epi32(c_lo, _mm512_cmp_ps_mask(lo, v_neg_thr, _CMP_GT_OQ), c_lo, v_one32);
    c_lo = _mm512_mask_add_epi32(c_lo, _mm512_cmp_ps_mask(lo, v_zero,    _CMP_GT_OQ), c_lo, v_one32);
    c_lo = _mm512_mask_add_epi32(c_lo, _mm512_cmp_ps_mask(lo, v_pos_thr, _CMP_GT_OQ), c_lo, v_one32);

    __m512i c_hi = _mm512_setzero_si512();
    c_hi = _mm512_mask_add_epi32(c_hi, _mm512_cmp_ps_mask(hi, v_neg_thr, _CMP_GT_OQ), c_hi, v_one32);
    c_hi = _mm512_mask_add_epi32(c_hi, _mm512_cmp_ps_mask(hi, v_zero,    _CMP_GT_OQ), c_hi, v_one32);
    c_hi = _mm512_mask_add_epi32(c_hi, _mm512_cmp_ps_mask(hi, v_pos_thr, _CMP_GT_OQ), c_hi, v_one32);

    __m512 lv_lo = _mm512_permutexvar_ps(c_lo, v_nf2_levels);
    __m512 lv_hi = _mm512_permutexvar_ps(c_hi, v_nf2_levels);
    float proj = dot32_tree_avx512(lo, lv_lo, hi, lv_hi);
    float ip_scale = (proj > 0.0f) ? (sq_sum / proj) : 0.0f;
    __m128i vhsc = _mm_cvtps_ph(_mm_set_ss(ip_scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    dst->half_scales[b][t] = (uint16_t)_mm_cvtsi128_si32(vhsc);

    __m256i idx32 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm512_cvtepi32_epi8(c_lo)),
        _mm512_cvtepi32_epi8(c_hi), 1);
    __m256i pk32 = _mm256_srli_epi32(_mm256_mullo_epi32(idx32, v_magic), 24);
    uint64_t pk64 = (uint64_t)_mm_cvtsi128_si64(_mm256_cvtepi32_epi8(pk32));
    dst->codes[b][0][byte_slot] = (uint8_t)(pk64 >>  0);
    dst->codes[b][1][byte_slot] = (uint8_t)(pk64 >>  8);
    dst->codes[b][2][byte_slot] = (uint8_t)(pk64 >> 16);
    dst->codes[b][3][byte_slot] = (uint8_t)(pk64 >> 24);
    dst->codes[b][4][byte_slot] = (uint8_t)(pk64 >> 32);
    dst->codes[b][5][byte_slot] = (uint8_t)(pk64 >> 40);
    dst->codes[b][6][byte_slot] = (uint8_t)(pk64 >> 48);
    dst->codes[b][7][byte_slot] = (uint8_t)(pk64 >> 56);
}

/* Single-pass register-resident `((k - mu_k) * inv_sigma_k) * s -> FWHT128 -> 4-wide sqrt -> NF2-IP pack`. */
LUT_KV_TARGET_AVX512
static void pack_k_page64_slots_lutattn_avx512(const float * restrict k_rows,
                                               int start_tok,
                                               int count,
                                               int zero_dst,
                                               const float * restrict mu_k,
                                               const float * restrict inv_sigma_k,
                                               lut_k_page64_t * restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;

    __m512 s0 = _mm512_load_ps(k_had_sign128_f32 +   0);
    __m512 s1 = _mm512_load_ps(k_had_sign128_f32 +  16);
    __m512 s2 = _mm512_load_ps(k_had_sign128_f32 +  32);
    __m512 s3 = _mm512_load_ps(k_had_sign128_f32 +  48);
    __m512 s4 = _mm512_load_ps(k_had_sign128_f32 +  64);
    __m512 s5 = _mm512_load_ps(k_had_sign128_f32 +  80);
    __m512 s6 = _mm512_load_ps(k_had_sign128_f32 +  96);
    __m512 s7 = _mm512_load_ps(k_had_sign128_f32 + 112);
    if (inv_sigma_k) {
        s0 = _mm512_mul_ps(s0, _mm512_loadu_ps(inv_sigma_k +   0));
        s1 = _mm512_mul_ps(s1, _mm512_loadu_ps(inv_sigma_k +  16));
        s2 = _mm512_mul_ps(s2, _mm512_loadu_ps(inv_sigma_k +  32));
        s3 = _mm512_mul_ps(s3, _mm512_loadu_ps(inv_sigma_k +  48));
        s4 = _mm512_mul_ps(s4, _mm512_loadu_ps(inv_sigma_k +  64));
        s5 = _mm512_mul_ps(s5, _mm512_loadu_ps(inv_sigma_k +  80));
        s6 = _mm512_mul_ps(s6, _mm512_loadu_ps(inv_sigma_k +  96));
        s7 = _mm512_mul_ps(s7, _mm512_loadu_ps(inv_sigma_k + 112));
    }

    const __m512  v_zero  = _mm512_setzero_ps();
    const __m512i v_one32 = _mm512_set1_epi32(1);
    const __m256i v_magic = _mm256_set1_epi32(0x01041040);
    const __m128  v_inv32 = _mm_set1_ps(1.0f / 32.0f);
    const __m128  v_eps   = _mm_set1_ps(LUT_KV_NF2_RMS_EPS);
    const __m512  v_nf2_levels = _mm512_setr_ps(
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);

    __m512 m0 = v_zero, m1 = v_zero, m2 = v_zero, m3 = v_zero;
    __m512 m4 = v_zero, m5 = v_zero, m6 = v_zero, m7 = v_zero;
    if (mu_k) {
        m0 = _mm512_loadu_ps(mu_k +   0); m1 = _mm512_loadu_ps(mu_k +  16);
        m2 = _mm512_loadu_ps(mu_k +  32); m3 = _mm512_loadu_ps(mu_k +  48);
        m4 = _mm512_loadu_ps(mu_k +  64); m5 = _mm512_loadu_ps(mu_k +  80);
        m6 = _mm512_loadu_ps(mu_k +  96); m7 = _mm512_loadu_ps(mu_k + 112);
    }

    for (int idx = 0; idx < count; ++idx) {
        const int t = start_tok + idx;
        const int byte_slot = k_tok_byte_slot(t);
        const float *row = k_rows + (size_t)idx * LUT_KV_D_HEAD;

        __m512 r0 = _mm512_loadu_ps(row +   0), r1 = _mm512_loadu_ps(row +  16);
        __m512 r2 = _mm512_loadu_ps(row +  32), r3 = _mm512_loadu_ps(row +  48);
        __m512 r4 = _mm512_loadu_ps(row +  64), r5 = _mm512_loadu_ps(row +  80);
        __m512 r6 = _mm512_loadu_ps(row +  96), r7 = _mm512_loadu_ps(row + 112);

        if (mu_k) {
            r0 = _mm512_sub_ps(r0, m0); r1 = _mm512_sub_ps(r1, m1);
            r2 = _mm512_sub_ps(r2, m2); r3 = _mm512_sub_ps(r3, m3);
            r4 = _mm512_sub_ps(r4, m4); r5 = _mm512_sub_ps(r5, m5);
            r6 = _mm512_sub_ps(r6, m6); r7 = _mm512_sub_ps(r7, m7);
        }
        r0 = _mm512_mul_ps(r0, s0); r1 = _mm512_mul_ps(r1, s1);
        r2 = _mm512_mul_ps(r2, s2); r3 = _mm512_mul_ps(r3, s3);
        r4 = _mm512_mul_ps(r4, s4); r5 = _mm512_mul_ps(r5, s5);
        r6 = _mm512_mul_ps(r6, s6); r7 = _mm512_mul_ps(r7, s7);

        fwht128_regs_avx512(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);

        float sq0 = sumsq32_tree_avx512(r0, r1);
        float sq1 = sumsq32_tree_avx512(r2, r3);
        float sq2 = sumsq32_tree_avx512(r4, r5);
        float sq3 = sumsq32_tree_avx512(r6, r7);

        /* Compute all 4 group RMS threshold sigmas in ONE 4-wide `_mm_sqrt_ps`. */
        __m128 vsq    = _mm_setr_ps(sq0, sq1, sq2, sq3);
        __m128 vsigma = _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(vsq, v_inv32), v_eps));
        float sig[4];
        _mm_storeu_ps(sig, vsigma);

        pack_nf2_k_group_regs_avx512(r0, r1, sq0, sig[0], 0, t, byte_slot, dst, v_zero, v_one32, v_magic, v_nf2_levels);
        pack_nf2_k_group_regs_avx512(r2, r3, sq1, sig[1], 1, t, byte_slot, dst, v_zero, v_one32, v_magic, v_nf2_levels);
        pack_nf2_k_group_regs_avx512(r4, r5, sq2, sig[2], 2, t, byte_slot, dst, v_zero, v_one32, v_magic, v_nf2_levels);
        pack_nf2_k_group_regs_avx512(r6, r7, sq3, sig[3], 3, t, byte_slot, dst, v_zero, v_one32, v_magic, v_nf2_levels);
    }
    _mm256_zeroupper();
}

/* Single-pass register-resident `((k - mu_k) * inv_sigma_k) * s -> FWHT128 -> 4-wide div/fp16 -> 16-bit mask NF1-IP pack`. */
LUT_KV_TARGET_AVX512
static void pack_k_nf1_page64_slots_lutattn_avx512(const float * restrict k_rows,
                                                   int start_tok,
                                                   int count,
                                                   int zero_dst,
                                                   const float * restrict mu_k,
                                                   const float * restrict inv_sigma_k,
                                                   lut_k_nf1_page64_t * restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;

    __m512 s0 = _mm512_load_ps(k_had_sign128_f32 +   0);
    __m512 s1 = _mm512_load_ps(k_had_sign128_f32 +  16);
    __m512 s2 = _mm512_load_ps(k_had_sign128_f32 +  32);
    __m512 s3 = _mm512_load_ps(k_had_sign128_f32 +  48);
    __m512 s4 = _mm512_load_ps(k_had_sign128_f32 +  64);
    __m512 s5 = _mm512_load_ps(k_had_sign128_f32 +  80);
    __m512 s6 = _mm512_load_ps(k_had_sign128_f32 +  96);
    __m512 s7 = _mm512_load_ps(k_had_sign128_f32 + 112);
    if (inv_sigma_k) {
        s0 = _mm512_mul_ps(s0, _mm512_loadu_ps(inv_sigma_k +   0));
        s1 = _mm512_mul_ps(s1, _mm512_loadu_ps(inv_sigma_k +  16));
        s2 = _mm512_mul_ps(s2, _mm512_loadu_ps(inv_sigma_k +  32));
        s3 = _mm512_mul_ps(s3, _mm512_loadu_ps(inv_sigma_k +  48));
        s4 = _mm512_mul_ps(s4, _mm512_loadu_ps(inv_sigma_k +  64));
        s5 = _mm512_mul_ps(s5, _mm512_loadu_ps(inv_sigma_k +  80));
        s6 = _mm512_mul_ps(s6, _mm512_loadu_ps(inv_sigma_k +  96));
        s7 = _mm512_mul_ps(s7, _mm512_loadu_ps(inv_sigma_k + 112));
    }

    const __m512 v_zero  = _mm512_setzero_ps();
    const __m128 v_z128  = _mm_setzero_ps();

    __m512 m0 = v_zero, m1 = v_zero, m2 = v_zero, m3 = v_zero;
    __m512 m4 = v_zero, m5 = v_zero, m6 = v_zero, m7 = v_zero;
    if (mu_k) {
        m0 = _mm512_loadu_ps(mu_k +   0); m1 = _mm512_loadu_ps(mu_k +  16);
        m2 = _mm512_loadu_ps(mu_k +  32); m3 = _mm512_loadu_ps(mu_k +  48);
        m4 = _mm512_loadu_ps(mu_k +  64); m5 = _mm512_loadu_ps(mu_k +  80);
        m6 = _mm512_loadu_ps(mu_k +  96); m7 = _mm512_loadu_ps(mu_k + 112);
    }

    for (int idx = 0; idx < count; ++idx) {
        const int t = start_tok + idx;
        const int byte_slot = k_tok_byte_slot(t);
        const float *row = k_rows + (size_t)idx * LUT_KV_D_HEAD;

        __m512 r0 = _mm512_loadu_ps(row +   0), r1 = _mm512_loadu_ps(row +  16);
        __m512 r2 = _mm512_loadu_ps(row +  32), r3 = _mm512_loadu_ps(row +  48);
        __m512 r4 = _mm512_loadu_ps(row +  64), r5 = _mm512_loadu_ps(row +  80);
        __m512 r6 = _mm512_loadu_ps(row +  96), r7 = _mm512_loadu_ps(row + 112);

        if (mu_k) {
            r0 = _mm512_sub_ps(r0, m0); r1 = _mm512_sub_ps(r1, m1);
            r2 = _mm512_sub_ps(r2, m2); r3 = _mm512_sub_ps(r3, m3);
            r4 = _mm512_sub_ps(r4, m4); r5 = _mm512_sub_ps(r5, m5);
            r6 = _mm512_sub_ps(r6, m6); r7 = _mm512_sub_ps(r7, m7);
        }
        r0 = _mm512_mul_ps(r0, s0); r1 = _mm512_mul_ps(r1, s1);
        r2 = _mm512_mul_ps(r2, s2); r3 = _mm512_mul_ps(r3, s3);
        r4 = _mm512_mul_ps(r4, s4); r5 = _mm512_mul_ps(r5, s5);
        r6 = _mm512_mul_ps(r6, s6); r7 = _mm512_mul_ps(r7, s7);

        fwht128_regs_avx512(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);

        float sq0 = sumsq32_tree_avx512(r0, r1);
        float sq1 = sumsq32_tree_avx512(r2, r3);
        float sq2 = sumsq32_tree_avx512(r4, r5);
        float sq3 = sumsq32_tree_avx512(r6, r7);

        float l1_0 = sumabs32_tree_avx512(r0, r1);
        float l1_1 = sumabs32_tree_avx512(r2, r3);
        float l1_2 = sumabs32_tree_avx512(r4, r5);
        float l1_3 = sumabs32_tree_avx512(r6, r7);

        __m128 vsq = _mm_setr_ps(sq0, sq1, sq2, sq3);
        __m128 vl1 = _mm_setr_ps(l1_0, l1_1, l1_2, l1_3);
        __mmask8 nz = (__mmask8)(_mm_cmp_ps_mask(vsq, v_z128, _CMP_GT_OQ) &
                                 _mm_cmp_ps_mask(vl1, v_z128, _CMP_GT_OQ));
        __m128  vsc  = _mm_maskz_div_ps(nz, vsq, vl1);
        __m128i vhsc = _mm_cvtps_ph(vsc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        uint64_t h64 = (uint64_t)_mm_cvtsi128_si64(vhsc);

        __m512 grp_lo[4] = { r0, r2, r4, r6 };
        __m512 grp_hi[4] = { r1, r3, r5, r7 };
        for (int b = 0; b < 4; ++b) {
            if (__builtin_expect(!(nz & (1u << b)), 0)) {
                dst->half_scales[b][t] = 0u;
                dst->codes[b][0][byte_slot] = 0u;
                dst->codes[b][1][byte_slot] = 0u;
                dst->codes[b][2][byte_slot] = 0u;
                dst->codes[b][3][byte_slot] = 0u;
            } else {
                dst->half_scales[b][t] = (uint16_t)(h64 >> (16 * b));
                uint32_t m_lo = (uint32_t)_mm512_cmp_ps_mask(grp_lo[b], v_zero, _CMP_GT_OQ);
                uint32_t m_hi = (uint32_t)_mm512_cmp_ps_mask(grp_hi[b], v_zero, _CMP_GT_OQ);
                dst->codes[b][0][byte_slot] = (uint8_t)(m_lo & 0xFFu);
                dst->codes[b][1][byte_slot] = (uint8_t)((m_lo >> 8) & 0xFFu);
                dst->codes[b][2][byte_slot] = (uint8_t)(m_hi & 0xFFu);
                dst->codes[b][3][byte_slot] = (uint8_t)((m_hi >> 8) & 0xFFu);
            }
        }
    }
    _mm256_zeroupper();
}

LUT_KV_ALWAYS_INLINE
__m128i encode_mxfp4_16_avx512(__m512 values, __m512 inv_scale) {
    const __m512 abs_scaled = _mm512_mul_ps(_mm512_abs_ps(values), inv_scale);
    const __m512 small = _mm512_min_ps(abs_scaled, _mm512_set1_ps(2.0f));
    __m512i codes = _mm512_cvt_roundps_epi32(
        _mm512_add_ps(small, small), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i one = _mm512_set1_epi32(1);
    codes = _mm512_mask_add_epi32(
        codes, _mm512_cmp_ps_mask(abs_scaled, _mm512_set1_ps(2.50f), _CMP_GT_OQ),
        codes, one);
    codes = _mm512_mask_add_epi32(
        codes, _mm512_cmp_ps_mask(abs_scaled, _mm512_set1_ps(3.50f), _CMP_GE_OQ),
        codes, one);
    codes = _mm512_mask_add_epi32(
        codes, _mm512_cmp_ps_mask(abs_scaled, _mm512_set1_ps(5.00f), _CMP_GT_OQ),
        codes, one);

    const __mmask16 negative = _mm512_movepi32_mask(_mm512_castps_si512(values));
    codes = _mm512_mask_or_epi32(
        codes, negative, codes, _mm512_set1_epi32(8));
    return _mm512_cvtepi32_epi8(codes);
}

LUT_KV_ALWAYS_INLINE
float max_abs_32_avx512(__m512 lo, __m512 hi) {
    __m512 maximum = _mm512_max_ps(_mm512_abs_ps(lo), _mm512_abs_ps(hi));
    __m256 m256 = _mm256_max_ps(
        _mm512_castps512_ps256(maximum), _mm512_extractf32x8_ps(maximum, 1));
    __m128 m128 = _mm_max_ps(
        _mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
    return _mm_cvtss_f32(m128);
}

LUT_KV_ALWAYS_INLINE
float mxfp4_power_of_two(int eb) {
    union { uint32_t u; float f; } scale = { (uint32_t)(127 + eb) << 23 };
    return scale.f;
}

LUT_KV_ALWAYS_INLINE
int mxfp4_eb_ceil_from_amax(float amax) {
    float q = amax / 6.0f;
    uint32_t qu;
    memcpy(&qu, &q, sizeof(qu));
    if (__builtin_expect(qu >= 0x00800000u, 1)) {
        int e = (int)((qu >> 23) & 0xFFu) - 127;
        int eb = e + ((qu & 0x007FFFFFu) != 0u ? 1 : 0);
        return (eb > 126) ? 126 : eb;
    }
    return -126;
}

LUT_KV_ALWAYS_INLINE
__m512i transpose_4x16_bytes_avx512(const uint8_t *row0,
                                    const uint8_t *row1,
                                    const uint8_t *row2,
                                    const uint8_t *row3) {
    __m512i rows = _mm512_castsi128_si512(
        _mm_loadu_si128((const __m128i *)row0));
    rows = _mm512_inserti32x4(
        rows, _mm_loadu_si128((const __m128i *)row1), 1);
    rows = _mm512_inserti32x4(
        rows, _mm_loadu_si128((const __m128i *)row2), 2);
    rows = _mm512_inserti32x4(
        rows, _mm_loadu_si128((const __m128i *)row3), 3);
    const __m512i indices =
        _mm512_load_si512((const __m512i *)k_transpose_4x16_idx);
    return _mm512_permutexvar_epi8(indices, rows);
}

LUT_KV_ALWAYS_INLINE
float approximate_mxfp4_error32_avx512(
        __m512 low_values,
        __m512 high_values,
        __m128i low_codes_u8,
        __m128i high_codes_u8,
        float scale) {
    const __m512 levels = _mm512_setr_ps(
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f);
    const __m512 scale_vec = _mm512_set1_ps(scale);
    const __m512 reconstructed_low = _mm512_mul_ps(
        _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(low_codes_u8), levels),
        scale_vec);
    const __m512 reconstructed_high = _mm512_mul_ps(
        _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(high_codes_u8), levels),
        scale_vec);
    const __m512 difference_low = _mm512_sub_ps(reconstructed_low, low_values);
    const __m512 difference_high = _mm512_sub_ps(reconstructed_high, high_values);
    const __m512 squared_error = _mm512_fmadd_ps(
        difference_low, difference_low,
        _mm512_mul_ps(difference_high, difference_high));
    return _mm512_reduce_add_ps(squared_error);
}

LUT_KV_ALWAYS_INLINE
void pack_v_group32_mse_avx512(const float * restrict group, __m512 lo, __m512 hi,
                               int eb_ceil, uint8_t *exponent_out,
                               uint8_t * restrict codes_out) {
    int candidate_exponents[3];
    float approximate_errors[3];
    uint8_t candidate_codes[3][32] __attribute__((aligned(32)));

    for (int delta = 0; delta < 3; ++delta) {
        int candidate_eb = eb_ceil - delta;
        if (candidate_eb < -126) candidate_eb = -126;
        candidate_exponents[delta] = candidate_eb;

        const float scale = mxfp4_power_of_two(candidate_eb);
        const __m512 inverse_scale_vec = _mm512_set1_ps(mxfp4_power_of_two(-candidate_eb));
        const __m128i low_codes =
            encode_mxfp4_16_avx512(lo, inverse_scale_vec);
        const __m128i high_codes =
            encode_mxfp4_16_avx512(hi, inverse_scale_vec);
        _mm_storeu_si128((__m128i *)candidate_codes[delta], low_codes);
        _mm_storeu_si128(
            (__m128i *)(candidate_codes[delta] + 16), high_codes);
        approximate_errors[delta] = approximate_mxfp4_error32_avx512(
            lo, hi, low_codes, high_codes, scale);
    }

    int best_delta = 0;
    int second_delta = 1;
    if (approximate_errors[second_delta] < approximate_errors[best_delta]) {
        int temporary = best_delta;
        best_delta = second_delta;
        second_delta = temporary;
    }
    if (approximate_errors[2] < approximate_errors[best_delta]) {
        second_delta = best_delta;
        best_delta = 2;
    } else if (approximate_errors[2] < approximate_errors[second_delta]) {
        second_delta = 2;
    }

    const float largest_error = fmaxf(
        approximate_errors[0],
        fmaxf(approximate_errors[1], approximate_errors[2]));
    const float winner_gap =
        approximate_errors[second_delta] - approximate_errors[best_delta];
    const float fallback_threshold = largest_error * 1.0e-4f + FLT_MIN * 128.0f;
    if (!isfinite(largest_error) || largest_error > FLT_MAX * 0.5f ||
            winner_gap <= fallback_threshold) {
        float exact_best_error = FLT_MAX;
        best_delta = -1;
        for (int delta = 0; delta < 3; ++delta) {
            const float scale = mxfp4_power_of_two(candidate_exponents[delta]);
            float exact_error = 0.0f;
            for (int channel = 0; channel < 32; ++channel) {
                const uint8_t code = candidate_codes[delta][channel];
                const float magnitude = k_mxfp4_levels[code & 7u];
                const float reconstructed =
                    ((code & 8u) ? -magnitude : magnitude) * scale;
                const float difference = reconstructed - group[channel];
                exact_error += difference * difference;
            }
            if (exact_error < exact_best_error) {
                exact_best_error = exact_error;
                best_delta = delta;
            }
        }
        if (best_delta < 0) {
            *exponent_out = (uint8_t)(127 + eb_ceil);
            _mm256_storeu_si256(
                (__m256i *)codes_out, _mm256_setzero_si256());
            return;
        }
    }

    *exponent_out = (uint8_t)(127 + candidate_exponents[best_delta]);
    _mm256_storeu_si256(
        (__m256i *)codes_out,
        _mm256_loadu_si256((const __m256i *)candidate_codes[best_delta]));
}

LUT_KV_TARGET_AVX512
static void pack_v_page64_avx512(const float * restrict v_rows,
                                 int count, int search,
                                 lut_v_page64_t * restrict dst) {
    memset(dst, 0, sizeof(*dst));

    uint8_t raw_codes[32][128] __attribute__((aligned(64)));

    for (int sub = 0; sub < 2; ++sub) {
        const int base_t = sub * 32;
        int panel_count = count - base_t;
        if (panel_count <= 0) break;
        if (panel_count > 32) panel_count = 32;
        memset(raw_codes, 0, sizeof(raw_codes));

        for (int tr = 0; tr < panel_count; ++tr) {
            const float *row =
                v_rows + (size_t)(base_t + tr) * LUT_KV_D_HEAD;
            for (int b = 0; b < 4; ++b) {
                __m512 lo = _mm512_loadu_ps(row + b * 32);
                __m512 hi = _mm512_loadu_ps(row + b * 32 + 16);
                const __mmask16 nonfinite_lo =
                    _mm512_cmp_ps_mask(lo, lo, _CMP_UNORD_Q) |
                    _mm512_cmp_ps_mask(
                        _mm512_abs_ps(lo), _mm512_set1_ps(INFINITY), _CMP_GE_OQ);
                const __mmask16 nonfinite_hi =
                    _mm512_cmp_ps_mask(hi, hi, _CMP_UNORD_Q) |
                    _mm512_cmp_ps_mask(
                        _mm512_abs_ps(hi), _mm512_set1_ps(INFINITY), _CMP_GE_OQ);
                if (nonfinite_lo | nonfinite_hi) {
                    _mm256_zeroupper();
                    pack_v_page64_scalar(v_rows, count, search, dst);
                    return;
                }
                float amax = max_abs_32_avx512(lo, hi);
                if (amax <= 0.0f) continue;
                const float max_safe = sqrtf(FLT_MAX) * (1.0f / 32.0f);
                if (amax > max_safe) {
                    _mm256_zeroupper();
                    pack_v_page64_scalar(v_rows, count, search, dst);
                    return;
                }

                const int eb_ceil = mxfp4_eb_ceil_from_amax(amax);
                if (!search) {
                    dst->exp[sub][b][tr] = (uint8_t)(127 + eb_ceil);
                    const __m512 inv_scale = _mm512_set1_ps(mxfp4_power_of_two(-eb_ceil));
                    _mm_storeu_si128(
                        (__m128i *)(raw_codes[tr] + b * 32),
                        encode_mxfp4_16_avx512(lo, inv_scale));
                    _mm_storeu_si128(
                        (__m128i *)(raw_codes[tr] + b * 32 + 16),
                        encode_mxfp4_16_avx512(hi, inv_scale));
                } else {
                    pack_v_group32_mse_avx512(
                        row + b * 32, lo, hi, eb_ceil,
                        &dst->exp[sub][b][tr],
                        raw_codes[tr] + b * 32);
                }
            }
        }

        for (int dp = 0; dp < 8; ++dp) {
            const int base_c = dp * 16;
            for (int g4 = 0; g4 < 4; ++g4) {
                const int lo_t = 4 * g4;
                const int hi_t = lo_t + 16;
                __m512i lo = transpose_4x16_bytes_avx512(
                    raw_codes[lo_t + 0] + base_c,
                    raw_codes[lo_t + 1] + base_c,
                    raw_codes[lo_t + 2] + base_c,
                    raw_codes[lo_t + 3] + base_c);
                __m512i hi = transpose_4x16_bytes_avx512(
                    raw_codes[hi_t + 0] + base_c,
                    raw_codes[hi_t + 1] + base_c,
                    raw_codes[hi_t + 2] + base_c,
                    raw_codes[hi_t + 3] + base_c);
                _mm512_store_si512(
                    (__m512i *)dst->qs[sub][dp][g4],
                    _mm512_or_si512(lo, _mm512_slli_epi16(hi, 4)));
            }
        }
    }
    _mm256_zeroupper();
}

LUT_KV_TARGET_AVX512
static int encode_v_row_nosearch_avx512(const float * restrict row,
                                        uint8_t exp_out[4],
                                        uint8_t codes_out[LUT_KV_D_HEAD]) {
    const __m512 v_inf = _mm512_set1_ps(INFINITY);
    const float max_safe = sqrtf(FLT_MAX) * (1.0f / 32.0f);
    for (int b = 0; b < 4; ++b) {
        __m512 lo = _mm512_loadu_ps(row + b * 32);
        __m512 hi = _mm512_loadu_ps(row + b * 32 + 16);
        __mmask16 nonfinite =
            _mm512_cmp_ps_mask(lo, lo, _CMP_UNORD_Q) |
            _mm512_cmp_ps_mask(_mm512_abs_ps(lo), v_inf, _CMP_GE_OQ) |
            _mm512_cmp_ps_mask(hi, hi, _CMP_UNORD_Q) |
            _mm512_cmp_ps_mask(_mm512_abs_ps(hi), v_inf, _CMP_GE_OQ);
        if (nonfinite) {
            _mm256_zeroupper();
            return 0;
        }
        float amax = max_abs_32_avx512(lo, hi);
        if (amax <= 0.0f) {
            exp_out[b] = 0u;
            memset(codes_out + b * 32, 0, 32);
            continue;
        }
        if (amax > max_safe) {
            _mm256_zeroupper();
            return 0;
        }
        int eb = mxfp4_eb_ceil_from_amax(amax);
        exp_out[b] = (uint8_t)(127 + eb);
        __m512 inv_scale = _mm512_set1_ps(mxfp4_power_of_two(-eb));
        _mm_storeu_si128((__m128i *)(codes_out + b * 32),
                         encode_mxfp4_16_avx512(lo, inv_scale));
        _mm_storeu_si128((__m128i *)(codes_out + b * 32 + 16),
                         encode_mxfp4_16_avx512(hi, inv_scale));
    }
    _mm256_zeroupper();
    return 1;
}

/* Vectorized AVX-512 query LUT prep: static sign * sigma_k, register-resident FWHT-128,
 * AVX-512 FP64 `q . mu_k`, and vectorized `max_pair_sum`.
 */
LUT_KV_TARGET_AVX512
static void prepare_query_lut_raw_avx512(const float * restrict mu_k,
                                         const float * restrict sigma_k,
                                         int has_calib,
                                         const float * restrict q_row,
                                         float scale,
                                         lut_kv_prepared_q_t * restrict pq) {
    const float score_log2_scale  = scale * LOG2_E_F;
    const float score_idx28_scale = score_log2_scale * 28.0f;
    const __m512 v_sls    = _mm512_set1_ps(score_log2_scale);
    const __m512 v_sidx28 = _mm512_set1_ps(score_idx28_scale);

    __m512 vq0 = _mm512_loadu_ps(q_row +   0), vq1 = _mm512_loadu_ps(q_row +  16);
    __m512 vq2 = _mm512_loadu_ps(q_row +  32), vq3 = _mm512_loadu_ps(q_row +  48);
    __m512 vq4 = _mm512_loadu_ps(q_row +  64), vq5 = _mm512_loadu_ps(q_row +  80);
    __m512 vq6 = _mm512_loadu_ps(q_row +  96), vq7 = _mm512_loadu_ps(q_row + 112);

    _mm512_store_ps(pq->q_raw_scaled +   0, _mm512_mul_ps(vq0, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  16, _mm512_mul_ps(vq1, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  32, _mm512_mul_ps(vq2, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  48, _mm512_mul_ps(vq3, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  64, _mm512_mul_ps(vq4, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  80, _mm512_mul_ps(vq5, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  96, _mm512_mul_ps(vq6, v_sls));
    _mm512_store_ps(pq->q_raw_scaled + 112, _mm512_mul_ps(vq7, v_sls));

    _mm512_store_ps(pq->q_raw_scaled_idx28 +   0, _mm512_mul_ps(vq0, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  16, _mm512_mul_ps(vq1, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  32, _mm512_mul_ps(vq2, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  48, _mm512_mul_ps(vq3, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  64, _mm512_mul_ps(vq4, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  80, _mm512_mul_ps(vq5, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  96, _mm512_mul_ps(vq6, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 + 112, _mm512_mul_ps(vq7, v_sidx28));

    double q_mu_dot = 0.0;
    if (has_calib && mu_k) {
        __m512d d0 = _mm512_setzero_pd();
        __m512d d1 = _mm512_setzero_pd();
        for (int i = 0; i < LUT_KV_D_HEAD; i += 16) {
            d0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q_row + i + 0)),
                                 _mm512_cvtps_pd(_mm256_loadu_ps(mu_k  + i + 0)), d0);
            d1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q_row + i + 8)),
                                 _mm512_cvtps_pd(_mm256_loadu_ps(mu_k  + i + 8)), d1);
        }
        q_mu_dot = _mm512_reduce_add_pd(_mm512_add_pd(d0, d1));
    }
    pq->q_mu_log2  = (float)(q_mu_dot * (double)score_log2_scale);
    pq->q_mu_idx28 = (float)(q_mu_dot * (double)score_idx28_scale);

    __m512 s0 = _mm512_load_ps(k_had_sign128_f32 +   0);
    __m512 s1 = _mm512_load_ps(k_had_sign128_f32 +  16);
    __m512 s2 = _mm512_load_ps(k_had_sign128_f32 +  32);
    __m512 s3 = _mm512_load_ps(k_had_sign128_f32 +  48);
    __m512 s4 = _mm512_load_ps(k_had_sign128_f32 +  64);
    __m512 s5 = _mm512_load_ps(k_had_sign128_f32 +  80);
    __m512 s6 = _mm512_load_ps(k_had_sign128_f32 +  96);
    __m512 s7 = _mm512_load_ps(k_had_sign128_f32 + 112);
    if (sigma_k) {
        s0 = _mm512_mul_ps(s0, _mm512_loadu_ps(sigma_k +   0));
        s1 = _mm512_mul_ps(s1, _mm512_loadu_ps(sigma_k +  16));
        s2 = _mm512_mul_ps(s2, _mm512_loadu_ps(sigma_k +  32));
        s3 = _mm512_mul_ps(s3, _mm512_loadu_ps(sigma_k +  48));
        s4 = _mm512_mul_ps(s4, _mm512_loadu_ps(sigma_k +  64));
        s5 = _mm512_mul_ps(s5, _mm512_loadu_ps(sigma_k +  80));
        s6 = _mm512_mul_ps(s6, _mm512_loadu_ps(sigma_k +  96));
        s7 = _mm512_mul_ps(s7, _mm512_loadu_ps(sigma_k + 112));
    }

    __m512 r0 = _mm512_mul_ps(vq0, s0);
    __m512 r1 = _mm512_mul_ps(vq1, s1);
    __m512 r2 = _mm512_mul_ps(vq2, s2);
    __m512 r3 = _mm512_mul_ps(vq3, s3);
    __m512 r4 = _mm512_mul_ps(vq4, s4);
    __m512 r5 = _mm512_mul_ps(vq5, s5);
    __m512 r6 = _mm512_mul_ps(vq6, s6);
    __m512 r7 = _mm512_mul_ps(vq7, s7);

    fwht128_regs_avx512(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);

    float q_rot[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    _mm512_store_ps(q_rot +   0, r0); _mm512_store_ps(q_rot +  16, r1);
    _mm512_store_ps(q_rot +  32, r2); _mm512_store_ps(q_rot +  48, r3);
    _mm512_store_ps(q_rot +  64, r4); _mm512_store_ps(q_rot +  80, r5);
    _mm512_store_ps(q_rot +  96, r6); _mm512_store_ps(q_rot + 112, r7);

    const __m512 vc_i0 = _mm512_setr_ps(
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2,
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2,
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2,
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2);
    const __m512 vc_i1 = _mm512_setr_ps(
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C2, -LUT_KV_NF2_C2, -LUT_KV_NF2_C2,
        -LUT_KV_NF2_C1, -LUT_KV_NF2_C1, -LUT_KV_NF2_C1, -LUT_KV_NF2_C1,
         LUT_KV_NF2_C1,  LUT_KV_NF2_C1,  LUT_KV_NF2_C1,  LUT_KV_NF2_C1,
         LUT_KV_NF2_C2,  LUT_KV_NF2_C2,  LUT_KV_NF2_C2,  LUT_KV_NF2_C2);
    const __m512  v_minf  = _mm512_set1_ps(-64.0f);
    const __m512  v_maxf  = _mm512_set1_ps(64.0f);
    const __m512i v_min63 = _mm512_set1_epi32(-63);
    const __m512i v_max63 = _mm512_set1_epi32(63);

    __m512 grp_lo[4] = { r0, r2, r4, r6 };
    __m512 grp_hi[4] = { r1, r3, r5, r7 };
    for (int b = 0; b < 4; ++b) {
        __m512 a0 = _mm512_abs_ps(grp_lo[b]);
        __m512 a1 = _mm512_abs_ps(grp_hi[b]);
        __m512 ps0 = _mm512_add_ps(a0, _mm512_permute_ps(a0, 0xB1));
        __m512 ps1 = _mm512_add_ps(a1, _mm512_permute_ps(a1, 0xB1));
        float max_pair_sum = _mm512_reduce_max_ps(_mm512_max_ps(ps0, ps1));
        float m_peak = LUT_KV_NF2_C2 * max_pair_sum;
        if (__builtin_expect(m_peak == 0.0f, 0)) {
            pq->lut_scale_idx28[b] = 0.0f;
            memset(pq->lut_u8[b], 63, sizeof(pq->lut_u8[b]));
        } else {
            const float *qb = q_rot + b * 32;
            float delta_q = m_peak / 63.0f;
            __m512 v_inv = _mm512_set1_ps(63.0f / m_peak);
            pq->lut_scale_idx28[b] = delta_q * score_idx28_scale;
            for (int p = 0; p < 16; ++p) {
                __m512 va = _mm512_mul_ps(_mm512_set1_ps(qb[2 * p + 0]), vc_i0);
                __m512 vb = _mm512_mul_ps(_mm512_set1_ps(qb[2 * p + 1]), vc_i1);
                __m512 tm = _mm512_mul_ps(_mm512_add_ps(va, vb), v_inv);
                tm = _mm512_max_ps(v_minf, _mm512_min_ps(v_maxf, tm));
                __m512i qi = _mm512_cvt_roundps_epi32(
                    tm, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                qi = _mm512_add_epi32(_mm512_max_epi32(v_min63, _mm512_min_epi32(v_max63, qi)), v_max63);
                _mm_store_si128((__m128i *)pq->lut_u8[b][p], _mm512_cvtepi32_epi8(qi));
            }
        }
    }
    _mm256_zeroupper();
}

/* Vectorized AVX-512 NF1 1-bit query LUT prep (512B INT8 LUT via sign-flip additions, 0 codebook multiplies). */
LUT_KV_TARGET_AVX512
static void prepare_query_lut_nf1_raw_avx512(const float * restrict mu_k,
                                             const float * restrict sigma_k,
                                             int has_calib,
                                             const float * restrict q_row,
                                             float scale,
                                             lut_kv_prepared_q_t * restrict pq) {
    const float score_log2_scale  = scale * LOG2_E_F;
    const float score_idx28_scale = score_log2_scale * 28.0f;
    const __m512 v_sls    = _mm512_set1_ps(score_log2_scale);
    const __m512 v_sidx28 = _mm512_set1_ps(score_idx28_scale);

    __m512 vq0 = _mm512_loadu_ps(q_row +   0), vq1 = _mm512_loadu_ps(q_row +  16);
    __m512 vq2 = _mm512_loadu_ps(q_row +  32), vq3 = _mm512_loadu_ps(q_row +  48);
    __m512 vq4 = _mm512_loadu_ps(q_row +  64), vq5 = _mm512_loadu_ps(q_row +  80);
    __m512 vq6 = _mm512_loadu_ps(q_row +  96), vq7 = _mm512_loadu_ps(q_row + 112);

    _mm512_store_ps(pq->q_raw_scaled +   0, _mm512_mul_ps(vq0, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  16, _mm512_mul_ps(vq1, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  32, _mm512_mul_ps(vq2, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  48, _mm512_mul_ps(vq3, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  64, _mm512_mul_ps(vq4, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  80, _mm512_mul_ps(vq5, v_sls));
    _mm512_store_ps(pq->q_raw_scaled +  96, _mm512_mul_ps(vq6, v_sls));
    _mm512_store_ps(pq->q_raw_scaled + 112, _mm512_mul_ps(vq7, v_sls));

    _mm512_store_ps(pq->q_raw_scaled_idx28 +   0, _mm512_mul_ps(vq0, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  16, _mm512_mul_ps(vq1, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  32, _mm512_mul_ps(vq2, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  48, _mm512_mul_ps(vq3, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  64, _mm512_mul_ps(vq4, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  80, _mm512_mul_ps(vq5, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 +  96, _mm512_mul_ps(vq6, v_sidx28));
    _mm512_store_ps(pq->q_raw_scaled_idx28 + 112, _mm512_mul_ps(vq7, v_sidx28));

    double q_mu_dot = 0.0;
    if (has_calib && mu_k) {
        __m512d d0 = _mm512_setzero_pd();
        __m512d d1 = _mm512_setzero_pd();
        for (int i = 0; i < LUT_KV_D_HEAD; i += 16) {
            d0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q_row + i + 0)),
                                 _mm512_cvtps_pd(_mm256_loadu_ps(mu_k  + i + 0)), d0);
            d1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(q_row + i + 8)),
                                 _mm512_cvtps_pd(_mm256_loadu_ps(mu_k  + i + 8)), d1);
        }
        q_mu_dot = _mm512_reduce_add_pd(_mm512_add_pd(d0, d1));
    }
    pq->q_mu_log2  = (float)(q_mu_dot * (double)score_log2_scale);
    pq->q_mu_idx28 = (float)(q_mu_dot * (double)score_idx28_scale);

    __m512 s0 = _mm512_load_ps(k_had_sign128_f32 +   0);
    __m512 s1 = _mm512_load_ps(k_had_sign128_f32 +  16);
    __m512 s2 = _mm512_load_ps(k_had_sign128_f32 +  32);
    __m512 s3 = _mm512_load_ps(k_had_sign128_f32 +  48);
    __m512 s4 = _mm512_load_ps(k_had_sign128_f32 +  64);
    __m512 s5 = _mm512_load_ps(k_had_sign128_f32 +  80);
    __m512 s6 = _mm512_load_ps(k_had_sign128_f32 +  96);
    __m512 s7 = _mm512_load_ps(k_had_sign128_f32 + 112);
    if (sigma_k) {
        s0 = _mm512_mul_ps(s0, _mm512_loadu_ps(sigma_k +   0));
        s1 = _mm512_mul_ps(s1, _mm512_loadu_ps(sigma_k +  16));
        s2 = _mm512_mul_ps(s2, _mm512_loadu_ps(sigma_k +  32));
        s3 = _mm512_mul_ps(s3, _mm512_loadu_ps(sigma_k +  48));
        s4 = _mm512_mul_ps(s4, _mm512_loadu_ps(sigma_k +  64));
        s5 = _mm512_mul_ps(s5, _mm512_loadu_ps(sigma_k +  80));
        s6 = _mm512_mul_ps(s6, _mm512_loadu_ps(sigma_k +  96));
        s7 = _mm512_mul_ps(s7, _mm512_loadu_ps(sigma_k + 112));
    }

    __m512 r0 = _mm512_mul_ps(vq0, s0);
    __m512 r1 = _mm512_mul_ps(vq1, s1);
    __m512 r2 = _mm512_mul_ps(vq2, s2);
    __m512 r3 = _mm512_mul_ps(vq3, s3);
    __m512 r4 = _mm512_mul_ps(vq4, s4);
    __m512 r5 = _mm512_mul_ps(vq5, s5);
    __m512 r6 = _mm512_mul_ps(vq6, s6);
    __m512 r7 = _mm512_mul_ps(vq7, s7);

    fwht128_regs_avx512(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);

    float q_rot[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    _mm512_store_ps(q_rot +   0, r0); _mm512_store_ps(q_rot +  16, r1);
    _mm512_store_ps(q_rot +  32, r2); _mm512_store_ps(q_rot +  48, r3);
    _mm512_store_ps(q_rot +  64, r4); _mm512_store_ps(q_rot +  80, r5);
    _mm512_store_ps(q_rot +  96, r6); _mm512_store_ps(q_rot + 112, r7);

    const int sb = (int)0x80000000u;
    const __m512 v_s0 = _mm512_castsi512_ps(_mm512_setr_epi32(
        sb, 0, sb, 0, sb, 0, sb, 0, sb, 0, sb, 0, sb, 0, sb, 0));
    const __m512 v_s1 = _mm512_castsi512_ps(_mm512_setr_epi32(
        sb, sb, 0, 0, sb, sb, 0, 0, sb, sb, 0, 0, sb, sb, 0, 0));
    const __m512 v_s2 = _mm512_castsi512_ps(_mm512_setr_epi32(
        sb, sb, sb, sb, 0, 0, 0, 0, sb, sb, sb, sb, 0, 0, 0, 0));
    const __m512 v_s3 = _mm512_castsi512_ps(_mm512_setr_epi32(
        sb, sb, sb, sb, sb, sb, sb, sb, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m512  v_minf  = _mm512_set1_ps(-64.0f);
    const __m512  v_maxf  = _mm512_set1_ps(64.0f);
    const __m512i v_min63 = _mm512_set1_epi32(-63);
    const __m512i v_max63 = _mm512_set1_epi32(63);
    const __m512i v_pad63 = _mm512_set1_epi8(63);

    __m512 grp_lo[4] = { r0, r2, r4, r6 };
    __m512 grp_hi[4] = { r1, r3, r5, r7 };
    for (int b = 0; b < 4; ++b) {
        __m512 a0  = _mm512_abs_ps(grp_lo[b]);
        __m512 a1  = _mm512_abs_ps(grp_hi[b]);
        __m512 ps0 = _mm512_add_ps(a0, _mm512_permute_ps(a0, 0xB1));
        __m512 ps1 = _mm512_add_ps(a1, _mm512_permute_ps(a1, 0xB1));
        __m512 qs0 = _mm512_add_ps(ps0, _mm512_permute_ps(ps0, 0x4E));
        __m512 qs1 = _mm512_add_ps(ps1, _mm512_permute_ps(ps1, 0x4E));
        float m_peak = _mm512_reduce_max_ps(_mm512_max_ps(qs0, qs1));
        if (__builtin_expect(m_peak == 0.0f, 0)) {
            pq->lut_scale_idx28[b] = 0.0f;
            memset(pq->lut_u8[b], 63, sizeof(pq->lut_u8[b]));
        } else {
            const float *qb = q_rot + b * 32;
            float delta_q = m_peak / 63.0f;
            __m512 v_inv = _mm512_set1_ps(63.0f / m_peak);
            pq->lut_scale_idx28[b] = delta_q * score_idx28_scale;
            for (int p = 0; p < 8; ++p) {
                __m512 va = _mm512_add_ps(_mm512_xor_ps(_mm512_set1_ps(qb[4 * p + 0]), v_s0),
                                          _mm512_xor_ps(_mm512_set1_ps(qb[4 * p + 1]), v_s1));
                __m512 vb = _mm512_add_ps(_mm512_xor_ps(_mm512_set1_ps(qb[4 * p + 2]), v_s2),
                                          _mm512_xor_ps(_mm512_set1_ps(qb[4 * p + 3]), v_s3));
                __m512 tm = _mm512_mul_ps(_mm512_add_ps(va, vb), v_inv);
                tm = _mm512_max_ps(v_minf, _mm512_min_ps(v_maxf, tm));
                __m512i qi = _mm512_cvt_roundps_epi32(
                    tm, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                qi = _mm512_add_epi32(_mm512_max_epi32(v_min63, _mm512_min_epi32(v_max63, qi)), v_max63);
                _mm_store_si128((__m128i *)pq->lut_u8[b][p], _mm512_cvtepi32_epi8(qi));
            }
            _mm512_store_si512((__m512i *)pq->lut_u8[b][8],  v_pad63);
            _mm512_store_si512((__m512i *)pq->lut_u8[b][12], v_pad63);
        }
    }
    _mm256_zeroupper();
}
