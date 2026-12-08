EXTENSION = pg_maxsim
EXTVERSION = 0.1.0

MODULE_big = pg_maxsim
OBJS = \
	src/multivec.o \
	src/simd_kernels.o \
	src/maxsim.o \
	src/muvera.o

DATA = sql/pg_maxsim--0.1.0.sql
DOCS = README.md
REGRESS = pg_maxsim
REGRESS_OPTS = --inputdir=tests

# Enable AVX2/FMA/POPCNT when targeting x86_64 (disable with OPTFLAGS="-O3" for portable builds)
UNAME_M := $(shell uname -m)
ifeq ($(OPTFLAGS),)
  ifeq ($(UNAME_M),x86_64)
    OPTFLAGS = -O3 -mavx2 -mfma -mpopcnt
  else ifeq ($(UNAME_M),aarch64)
    OPTFLAGS = -O3
  else
    OPTFLAGS = -O3
  endif
endif

PG_CFLAGS += $(OPTFLAGS) -Wall -Wno-unused-parameter

PG_CONFIG ?= pg_config
PGXS := $(shell $(PG_CONFIG) --pgxs)
include $(PGXS)
