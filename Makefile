# Build qwen3_engine_optimized on macOS (Apple Silicon / Intel) and Linux (ARM64 / x86_64).
# Uses pure C11 + POSIX pthreads + ARM NEON/DotProd/I8MM/FP16 intrinsics (with scalar fallback).
# Zero external runtime dependencies beyond libc, libm, and libpthread.

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
CC ?= cc

BASE_CFLAGS := -O3 -DNDEBUG -pipe -Wall -fno-math-errno -fno-trapping-math

ifeq ($(UNAME_M),arm64)
ARCH_CFLAGS := -mcpu=native
else ifeq ($(UNAME_M),aarch64)
ARCH_CFLAGS := -mcpu=native
else
ARCH_CFLAGS := -march=native
endif

CFLAGS ?= $(BASE_CFLAGS) $(ARCH_CFLAGS)
LDFLAGS ?=

all: qwen3_engine_optimized

qwen3_engine_optimized: qwen3_engine.c cJSON.c cJSON.h
	$(CC) $(CFLAGS) qwen3_engine.c cJSON.c -lpthread -lm $(LDFLAGS) -o qwen3_engine_optimized

clean:
	rm -f qwen3_engine_optimized

.PHONY: all clean
