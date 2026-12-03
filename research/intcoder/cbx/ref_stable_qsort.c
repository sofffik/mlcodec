/* a stable qsort for the reference build (glibc's qsort is a merge sort: equal keys keep their order; mingw's is not).
 * compile ggml-quants.c with -Dqsort=stable_qsort -include ref_stable_qsort.h to test whether sort ties explain a mismatch. */
#include <stdlib.h>
#include <string.h>
void stable_qsort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *)) {
    char *a = (char *)base, tmp[64]; size_t i, j;
    if (size > sizeof tmp) abort();
    for (i = 1; i < n; i++) {                       /* insertion sort: stable, n is 32 here */
        memcpy(tmp, a + i * size, size);
        for (j = i; j > 0 && cmp(a + (j - 1) * size, tmp) > 0; j--) memcpy(a + j * size, a + (j - 1) * size, size);
        memcpy(a + j * size, tmp, size);
    }
}
