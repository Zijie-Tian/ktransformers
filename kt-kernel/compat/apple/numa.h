#ifndef KT_APPLE_NUMA_STUB_H
#define KT_APPLE_NUMA_STUB_H

#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bitmask {
    unsigned long size;
    unsigned long *maskp;
};

static inline int numa_available(void) { return -1; }
static inline int numa_max_node(void) { return 0; }
static inline int numa_num_configured_nodes(void) { return 1; }
static inline int numa_node_of_cpu(int cpu) { (void)cpu; return 0; }
static inline int sched_getcpu(void) { return 0; }

static inline struct bitmask *numa_bitmask_alloc(unsigned int n) {
    struct bitmask *bm = (struct bitmask *)calloc(1, sizeof(struct bitmask));
    if (bm) {
        bm->size = n ? (unsigned long)n : 1UL;
        bm->maskp = (unsigned long *)calloc(1, sizeof(unsigned long));
    }
    return bm;
}

static inline struct bitmask *numa_bitmask_setbit(struct bitmask *bmp, unsigned int n) {
    if (bmp && bmp->maskp && n < (unsigned int)(sizeof(unsigned long) * 8u)) {
        bmp->maskp[0] |= (1UL << n);
    }
    return bmp;
}

static inline void numa_bind(struct bitmask *bmp) { (void)bmp; }

static inline void numa_bitmask_free(struct bitmask *bmp) {
    if (bmp) {
        free(bmp->maskp);
        free(bmp);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* KT_APPLE_NUMA_STUB_H */
