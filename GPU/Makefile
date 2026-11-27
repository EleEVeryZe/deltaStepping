
NVCC := nvcc

IMPLICIT_SRC := delta-stepping-baseline-implicit.cu
EXPLICIT_SRC := delta-stepping-baseline-explicit.cu
NEAR_FAR_SRC := near-far-baseline.cu
TARGET := bin/$(IMPLICIT_SRC:.cu=)
EXPLICIT_TARGET := bin/$(EXPLICIT_SRC:.cu=)
NEAR_FAR_TARGET := bin/$(NEAR_FAR_SRC:.cu=)
COMMON_SRC := ../common/weighted_csr.cpp
COMMON_DEPS := delta-stepping-common.cuh ../common/weighted_csr.h Makefile

ARCH ?= sm_120

NVCCFLAGS := -O2 -std=c++17 -arch=$(ARCH) -lineinfo

.PHONY: all implicit explicit near-far run clean

all: implicit explicit near-far

implicit: $(TARGET)

explicit: $(EXPLICIT_TARGET)

near-far: $(NEAR_FAR_TARGET)

$(TARGET): $(IMPLICIT_SRC) $(COMMON_SRC) $(COMMON_DEPS)
	mkdir -p "$(@D)"
	$(NVCC) $(NVCCFLAGS) $< $(COMMON_SRC) -o "$@"

$(EXPLICIT_TARGET): $(EXPLICIT_SRC) $(COMMON_SRC) $(COMMON_DEPS)
	mkdir -p "$(@D)"
	$(NVCC) $(NVCCFLAGS) $< $(COMMON_SRC) -o "$@"

$(NEAR_FAR_TARGET): $(NEAR_FAR_SRC) $(COMMON_SRC) $(COMMON_DEPS)
	mkdir -p "$(@D)"
	$(NVCC) $(NVCCFLAGS) $< $(COMMON_SRC) -o "$@"

run: $(TARGET)
	"$(abspath $(TARGET))"

clean:
	rm -f "$(TARGET)" "$(EXPLICIT_TARGET)" "$(NEAR_FAR_TARGET)"
