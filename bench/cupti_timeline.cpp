// CUDA_INJECTION64_PATH library: write kernels and copies as CSV (stream,kind,start_ns,end_ns,bytes,name) to CUPTI_TIMELINE. See bench/timeline_report.py.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
static FILE * out;
static void CUPTIAPI request(uint8_t ** buf, size_t * size, size_t * max) {
    *size = 16 << 20; *max = 0; *buf = (uint8_t *) aligned_alloc(8, *size);
}
static void CUPTIAPI complete(CUcontext, uint32_t, uint8_t * buf, size_t, size_t valid) {
    CUpti_Activity * r = nullptr;
    while (cuptiActivityGetNextRecord(buf, valid, &r) == CUPTI_SUCCESS) {
        if (r->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto * k = (CUpti_ActivityKernel9 *) r;
            fprintf(out, "%u,K,%llu,%llu,0,%s\n", k->streamId, (unsigned long long) k->start, (unsigned long long) k->end, k->name);
        } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto * m = (CUpti_ActivityMemcpy5 *) r;
            fprintf(out, "%u,M%d,%llu,%llu,%llu,src%d\n", m->streamId, m->copyKind, (unsigned long long) m->start, (unsigned long long) m->end, (unsigned long long) m->bytes, m->srcKind);
        }
    }
    free(buf);
}
static void finish() { cuptiActivityFlushAll(1); fclose(out); }
extern "C" int InitializeInjection(void) {
    const char * path = getenv("CUPTI_TIMELINE");
    if (!path || !(out = fopen(path, "w"))) return 0;
    cuptiActivityRegisterCallbacks(request, complete);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    atexit(finish);
    return 1;
}
