# Build qwen3_engine on macOS (clang + Homebrew libomp) and Linux (gcc + libgomp).
# Apple clang has no -ladvance/-lgomp support; OpenMP runtime is libomp there.

UNAME_S := $(shell uname -s)
CC ?= cc
CFLAGS ?= -O3 -DNDEBUG -pipe -Wall
LDFLAGS ?=

ifeq ($(UNAME_S),Darwin)
OMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null)
INCLUDES := -I$(OMP_PREFIX)/include
OMP_LIBDIR := -L$(OMP_PREFIX)/lib -Wl,-rpath,$(OMP_PREFIX)/lib
OMP_LIBS := -lomp
else
# Linux: gcc -fopenmp links libgomp automatically; no extra -I/-L needed
# unless libomp is installed from a non-default prefix.
INCLUDES :=
OMP_LIBDIR :=
OMP_LIBS :=
endif

all: qwen3_engine_optimized

qwen3_engine_optimized: qwen3_engine.c cJSON.c cJSON.h
	$(CC) $(CFLAGS) -Xpreprocessor -fopenmp qwen3_engine.c cJSON.c \
		$(INCLUDES) $(OMP_LIBDIR) $(OMP_LIBS) -lm $(LDFLAGS) \
		-o qwen3_engine_optimized

clean:
	rm -f qwen3_engine_optimized

.PHONY: all clean
