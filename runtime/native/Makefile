# SPDX-License-Identifier: Apache-2.0
# Build pure open-source Hi3403 / SS928V100 on-board C helpers directly on aarch64 board.
#
# Targets:
#   libfast_spec.so         — Freestanding ARMv8-A Cortex-A55 C accelerator (zero libc deps)
#   libpico_mmz_anyaddr.so  — Community 6.6 kernel MMZ bump allocator LD_PRELOAD helper
#   libpico_mpi_stubs.so    — Live HDMI desktop coexistence MPI symbol shim

CC ?= gcc
CFLAGS_FAST := -O3 -fPIC -shared -nostdlib -fno-builtin -fno-stack-protector -Wall -Wextra
CFLAGS_SHIM := -O2 -fPIC -shared -Wall -Wextra

.PHONY: all clean fast_spec shims

all: fast_spec shims

fast_spec: libfast_spec.so

shims: libpico_mmz_anyaddr.so libpico_mpi_stubs.so

libfast_spec.so: fast_spec.c
	$(CC) $(CFLAGS_FAST) -o $@ $<

libpico_mmz_anyaddr.so: pico_mmz_anyaddr.c
	$(CC) $(CFLAGS_SHIM) -o $@ $< -ldl

libpico_mpi_stubs.so: pico_mpi_stubs.c
	$(CC) $(CFLAGS_SHIM) -o $@ $<

clean:
	rm -f libfast_spec.so libpico_mmz_anyaddr.so libpico_mpi_stubs.so
