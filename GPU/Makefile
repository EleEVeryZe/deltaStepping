
NVCC := nvcc

IMPLICIT_SRC := delta-stepping-baseline-implicit.cu
EXPLICIT_SRC := delta-stepping-baseline-explicit.cu
TARGET := bin/$(IMPLICIT_SRC:.cu=)
EXPLICIT_TARGET := bin/$(EXPLICIT_SRC:.cu=)
COMMON_SRC := ../common/weighted_csr.cpp
COMMON_DEPS := ../common/weighted_csr.h Makefile

ARCH ?= sm_120

NVCCFLAGS := -O2 -std=c++17 -arch=$(ARCH) -lineinfo

.PHONY: all implicit explicit run clean

all: implicit explicit

implicit: $(TARGET)

explicit: $(EXPLICIT_TARGET)

$(TARGET): $(IMPLICIT_SRC) $(COMMON_SRC) $(COMMON_DEPS)
	mkdir -p "$(@D)"
	$(NVCC) $(NVCCFLAGS) $< $(COMMON_SRC) -o "$@"

$(EXPLICIT_TARGET): $(EXPLICIT_SRC) $(COMMON_SRC) $(COMMON_DEPS)
	mkdir -p "$(@D)"
	$(NVCC) $(NVCCFLAGS) $< $(COMMON_SRC) -o "$@"

run: $(TARGET)
	"$(abspath $(TARGET))"

clean:
	rm -f "$(TARGET)" "$(EXPLICIT_TARGET)"
