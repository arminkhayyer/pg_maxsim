EXTENSION = pg_maxsim
EXTVERSION = 0.2.0

MODULE_big = pg_maxsim
OBJS = \
	src/multivec.o \
	src/simd_kernels.o \
	src/maxsim.o \
	src/muvera.o

# Full install script for the current version plus every upgrade script
DATA = $(wildcard sql/$(EXTENSION)--*.sql)
DOCS = README.md
REGRESS = pg_maxsim
REGRESS_OPTS = --inputdir=tests

# SIMD kernels are chosen at runtime (AVX2+FMA / POPCNT on x86-64, NEON on
# AArch64), so the default build is portable and still fast. Override OPTFLAGS
# to tune, or add -DPG_MAXSIM_NO_SIMD to force the portable kernels.
OPTFLAGS ?= -O3
PG_CFLAGS += $(OPTFLAGS)

PG_CONFIG ?= pg_config
PGXS := $(shell $(PG_CONFIG) --pgxs)
include $(PGXS)
