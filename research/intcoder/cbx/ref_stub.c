#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
float ggml_table_f32_f16[1 << 16];
void ggml_abort(const char *file, int line, const char *fmt, ...) { fprintf(stderr, "ggml abort %s:%d %s", file, line, fmt); abort(); }
#include <stddef.h>
#include <stdint.h>
size_t ggml_row_size(int type, int64_t ne) { (void)type; (void)ne; return 0; }
size_t ggml_type_size(int type) { (void)type; return 0; }
const char *ggml_type_name(int type) { (void)type; return "?"; }
