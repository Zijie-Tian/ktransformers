/* NEON packers for the canonical zero-search format. The scalar search paths
 * remain the reference for the optional MSE search modes. */
LUT_KV_TARGET_NEON
static inline float pack_max_abs32_neon(const float *values) {
    float32x4_t peak = vabsq_f32(vld1q_f32(values));
    for (int i = 4; i < 32; i += 4) {
        peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(values + i)));
    }
    return vmaxvq_f32(peak);
}

/* Rows are the four 32-channel groups; after transposition, vector lane b is
 * group b. Each lane can then visit channels in the same order as scalar. */
LUT_KV_TARGET_NEON
static inline float32x4x4_t load_four_group_channels_neon(const float *row) {
    float32x4_t a = vld1q_f32(row),      b = vld1q_f32(row + 32);
    float32x4_t c = vld1q_f32(row + 64), d = vld1q_f32(row + 96);
    float32x4_t ab0 = vzip1q_f32(a, b), ab1 = vzip2q_f32(a, b);
    float32x4_t cd0 = vzip1q_f32(c, d), cd1 = vzip2q_f32(c, d);
    float32x4x4_t channels = {{
        vcombine_f32(vget_low_f32(ab0),  vget_low_f32(cd0)),
        vcombine_f32(vget_high_f32(ab0), vget_high_f32(cd0)),
        vcombine_f32(vget_low_f32(ab1),  vget_low_f32(cd1)),
        vcombine_f32(vget_high_f32(ab1), vget_high_f32(cd1))
    }};
    return channels;
}

LUT_KV_TARGET_NEON
static void pack_k_page64_nosearch_neon(const float *restrict k_rows,
                                        int count, int skip_prefix,
                                        lut_k_page64_t *restrict dst) {
    memset(dst, 0, sizeof(*dst));
    const float32x4_t zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f);
    for (int t = skip_prefix; t < count; ++t) {
        const float *row = k_rows + (size_t)t * LUT_KV_D_HEAD;
        int slot = k_tok_byte_slot(t);
        float peaks[4];
        for (int b = 0; b < 4; ++b) peaks[b] = pack_max_abs32_neon(row + 32*b);
        float32x4_t max_abs = vld1q_f32(peaks);
        uint32x4_t active = vcgtq_f32(max_abs, zero);
        float32x4_t clipped = vdivq_f32(vmulq_n_f32(max_abs, LUT_KV_DEFAULT_CLIP_RATIO),
                                        vdupq_n_f32(1.5f));
        float32x4_t scale = vcvt_f32_f16(vcvt_f16_f32(clipped));
        float32x4_t inv = vdivq_f32(one, vbslq_f32(vcgtq_f32(scale, zero), scale, one));
        float32x4_t gg = zero, zz = zero, gz = zero;

        for (int sg = 0; sg < 8; ++sg) {
            float32x4x4_t channels = load_four_group_channels_neon(row + 4*sg);
            uint32x4_t packed = vdupq_n_u32(0);
            for (int j = 0; j < 4; ++j) {
                float32x4_t x = channels.val[j];
                int32x4_t q = vcvtnq_s32_f32(vaddq_f32(vmulq_f32(x, inv), vdupq_n_f32(1.5f)));
                q = vminq_s32(vdupq_n_s32(3), vmaxq_s32(vdupq_n_s32(0), q));
                float32x4_t z = vcvtq_f32_s32(vsubq_s32(vaddq_s32(q, q), vdupq_n_s32(3)));
                gg = vaddq_f32(gg, vmulq_f32(x, x));
                zz = vaddq_f32(zz, vmulq_f32(z, z));
                gz = vaddq_f32(gz, vmulq_f32(x, z));
                uint32x4_t bits = vreinterpretq_u32_s32(q);
                uint32x4_t planes = vorrq_u32(vandq_u32(bits, vdupq_n_u32(1)),
                                              vshlq_n_u32(vandq_u32(bits, vdupq_n_u32(2)), 3));
                packed = vorrq_u32(packed, vshlq_u32(planes, vdupq_n_s32(j)));
            }
            uint32_t codes[4];
            vst1q_u32(codes, vandq_u32(active, packed));
            for (int b = 0; b < 4; ++b) dst->codes[b][sg][slot] = (uint8_t)codes[b];
        }
        uint32x4_t valid = vcgtq_f32(gz, zero);
        float32x4_t hs_ip = vdivq_f32(gg, vbslq_f32(valid, gz, one));
        float32x4_t hs_np = vsqrtq_f32(vdivq_f32(gg, zz));
        float32x4_t twice_hs = vbslq_f32(valid, vaddq_f32(hs_ip, hs_np), scale);
        uint16_t half[4];
        vst1_u16(half, vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(twice_hs, 0.5f))));
        for (int b = 0; b < 4; ++b) dst->half_scales[b][t] = half[b];
    }
}

/* Magnitudes up to two form a uniform half-step grid. The three remaining
 * cutoffs alternate exclusive/inclusive/exclusive to implement even ties. */
LUT_KV_TARGET_NEON
static inline uint32x4_t encode_four_values_neon(float32x4_t values, float inv_scale) {
    float32x4_t mag = vmulq_n_f32(vabsq_f32(values), inv_scale);
    float32x4_t small = vminq_f32(mag, vdupq_n_f32(2.0f));
    uint32x4_t codes = vcvtnq_u32_f32(vaddq_f32(small, small));
    codes = vsubq_u32(codes, vcgtq_f32(mag, vdupq_n_f32(2.5f)));
    codes = vsubq_u32(codes, vcgeq_f32(mag, vdupq_n_f32(3.5f)));
    codes = vsubq_u32(codes, vcgtq_f32(mag, vdupq_n_f32(5.0f)));
    uint32x4_t sign = vshlq_n_u32(vshrq_n_u32(vreinterpretq_u32_f32(values), 31), 3);
    return vorrq_u32(codes, sign);
}

LUT_KV_TARGET_NEON
static inline uint8x16_t encode_16_values_neon(const float *values, float inv_scale) {
    uint16x8_t lo = vcombine_u16(vmovn_u32(encode_four_values_neon(vld1q_f32(values), inv_scale)),
                                 vmovn_u32(encode_four_values_neon(vld1q_f32(values + 4), inv_scale)));
    uint16x8_t hi = vcombine_u16(vmovn_u32(encode_four_values_neon(vld1q_f32(values + 8), inv_scale)),
                                 vmovn_u32(encode_four_values_neon(vld1q_f32(values + 12), inv_scale)));
    return vcombine_u8(vmovn_u16(lo), vmovn_u16(hi));
}

static void pack_v_page64_scalar(const float *restrict, int, int, lut_v_page64_t *restrict);

LUT_KV_TARGET_NEON
static void pack_v_page64_nosearch_neon(const float *restrict v_rows, int count,
                                        lut_v_page64_t *restrict dst) {
    memset(dst->exp, 0, sizeof(dst->exp));
    for (int sub = 0; sub < 2; ++sub) {
        uint8_t codes[32][128];
        int valid = count - 32*sub;
        if (valid < 0) valid = 0;
        if (valid > 32) valid = 32;
        if (valid < 32) memset(codes[valid], 0, (size_t)(32-valid)*128);
        for (int t = 0; t < valid; ++t) {
            const float *row = v_rows + (size_t)(32*sub+t) * LUT_KV_D_HEAD;
            for (int b = 0; b < 4; ++b) {
                const float *group = row + 32*b;
                float peak = pack_max_abs32_neon(group);
                if (peak == 0) {
                    memset(codes[t] + 32*b, 0, 32);
                    continue;
                }
                /* The scalar packer can reject its only candidate if the
                 * reconstruction error overflows or the input is nonfinite. */
                if (!(peak < 1e18f)) {
                    pack_v_page64_scalar(v_rows, count, 0, dst);
                    return;
                }
                int eb = (int)fminf(126.0f, fmaxf(-126.0f, ceilf(log2f(peak / 6.0f))));
                dst->exp[sub][b][t] = (uint8_t)(127 + eb);
                float inv = ldexpf(1.0f, -eb);
                vst1q_u8(codes[t] + 32*b, encode_16_values_neon(group, inv));
                vst1q_u8(codes[t] + 32*b+16, encode_16_values_neon(group+16, inv));
            }
        }
        for (int dp = 0; dp < 8; ++dp) {
            for (int g4 = 0; g4 < 4; ++g4) {
                uint8x16x4_t rows;
                for (int lane = 0; lane < 4; ++lane) {
                    int t = 4*g4 + lane;
                    uint8x16_t low = vld1q_u8(codes[t] + dp*16);
                    uint8x16_t high = vld1q_u8(codes[t+16] + dp*16);
                    rows.val[lane] = vorrq_u8(low, vshlq_n_u8(high, 4));
                }
                /* ST4 performs the 4-token by 16-channel transpose on store. */
                vst4q_u8(dst->qs[sub][dp][g4], rows);
            }
        }
    }
}
