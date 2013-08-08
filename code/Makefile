SHELL=/bin/bash
# OS Name (Linux or Darwin)
OSUPPER = $(shell uname -s 2>/dev/null | tr [:lower:] [:upper:])
OSLOWER = $(shell uname -s 2>/dev/null | tr [:upper:] [:lower:])

# Flags to detect 32-bit or 64-bit OS platform
OS_SIZE = $(shell uname -m | sed -e "s/i.86/32/" -e "s/x86_64/64/")
OS_ARCH = $(shell uname -m | sed -e "s/i386/i686/")

# These flags will override any settings
ifeq ($(i386),1)
	OS_SIZE = 32
	OS_ARCH = i686
endif

ifeq ($(x86_64),1)
	OS_SIZE = 64
	OS_ARCH = x86_64
endif

# Location of the CUDA Toolkit binaries and libraries
CUDA_PATH ?= /usr/local/cuda
#ifeq ($(shell [[ "$$(hostname)" == gerhard-305U1A || "$$(hostname)" == gerhard-uu-cuda ]] && echo true),true)
#	CUDA_PATH ?= /usr/local/cuda-5.0
#endif
CUDA_INC_PATH   ?= $(CUDA_PATH)/include
CUDA_LIB_PATH   ?= $(CUDA_PATH)/lib
CUDA_BIN_PATH   ?= $(CUDA_PATH)/bin

# Common binaries
NVCC            ?= $(CUDA_BIN_PATH)/nvcc
GCC             ?= g++

# Extra user flags
#EXTRA_NVCCFLAGS ?= --ptxas-options=-v
EXTRA_NVCCFLAGS ?= 
EXTRA_LDFLAGS   ?= -L/usr/local/lib
EXTRA_CCFLAGS   ?= -Wall -O3
DFLAGS		?= -DCUDA_ERROR_CHECK -DCUDA_TIME

# CUDA code generation flags
GENCODE_SM10    := -gencode arch=compute_10,code=sm_10
GENCODE_SM13    := -gencode arch=compute_13,code=sm_13
GENCODE_SM20    := -gencode arch=compute_20,code=sm_20
GENCODE_SM30    := -gencode arch=compute_30,code=sm_30 -gencode arch=compute_35,code=sm_35
#GENCODE_FLAGS   := $(GENCODE_SM10) $(GENCODE_SM20) $(GENCODE_SM30)
GENCODE_FLAGS   := $(GENCODE_SM20)

ifeq ($(OS_SIZE),32)
LDFLAGS   := -L$(CUDA_LIB_PATH) -lcudart -lcufft
CCFLAGS   := -m32
else
LDFLAGS   := -L$(CUDA_LIB_PATH)64 -lcudart -lcufft
CCFLAGS   := -m64
endif

# OS-architecture specific flags
ifeq ($(OS_SIZE),32)
      NVCCFLAGS := -m32
else
      NVCCFLAGS := -m64
endif

# Common includes and paths for CUDA
INCLUDES      := -I$(CUDA_INC_PATH) 
#LDFLAGS       += $(LIBPATH_OPENGL)
LDFLAGS       += -lboost_filesystem -lboost_system
CCFLAGS		+= -fno-strict-aliasing


# Target rules
all: build tags

build: particles particles_comp

particleSystem_cu.o: particleSystem_cuda.cu particles_kernel_impl.cuh
	$(NVCC) $(NVCCFLAGS) $(EXTRA_NVCCFLAGS) $(DFLAGS) $(GENCODE_FLAGS) $(INCLUDES) -o $@ -c $<

particles.o: particles.cpp particleSystem.h
	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(DFLAGS) $(INCLUDES) -o $@ -c $<

particleSystem.o: particleSystem.cpp particleSystem.h particleSystem.cuh particles_kernel.cuh
	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(DFLAGS) $(INCLUDES) -o $@ -c $<

particleSystem_comp.o: particleSystem.cpp particleSystem.h particleSystem.cuh particles_kernel.cuh
	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(DFLAGS) -DCOMP $(INCLUDES) -o $@ -c $<

error_analysis.o: error_analysis.cpp error_analysis.hpp
	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(DFLAGS) $(INCLUDES) -o $@ -c $<

boost_rng.o: boost_rng.cpp boost_rng.hpp
	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(DFLAGS) $(INCLUDES) -o $@ -c $<

particles: particles.o particleSystem_cu.o particleSystem.o error_analysis.o boost_rng.o
	$(GCC) $(CCFLAGS) -o $@ $+ $(LDFLAGS) $(EXTRA_LDFLAGS)

particles_comp: particles.o particleSystem_cu.o particleSystem_comp.o error_analysis.o boost_rng.o
	$(GCC) $(CCFLAGS) -o $@ $+ $(LDFLAGS) $(EXTRA_LDFLAGS)

clean:
	rm -f particles particles_comp tags *.o

tags: $(shell find . -name '*.[ch]*') $(shell find ../cuda_helper -name '*.[ch]*')
	@echo 'creating tags...'
	@ctags --language-force=c++ --c-kinds=+p $^

.PHONY: all build clean
