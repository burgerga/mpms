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

# Flags to detect either a Linux system (linux) or Mac OSX (darwin)
DARWIN = $(strip $(findstring DARWIN, $(OSUPPER)))

# Location of the CUDA Toolkit binaries and libraries
CUDA_PATH ?= /usr/local/cuda
ifeq ($(shell [[ "$$(hostname)" == gerhard-305U1A || "$$(hostname)" == gerhard-uu-cuda ]] && echo true),true)
	CUDA_PATH ?= /usr/local/cuda-5.0
endif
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

# OS-specific build flags
ifneq ($(DARWIN),) 
      LDFLAGS   := -Xlinker -rpath $(CUDA_LIB_PATH) -L$(CUDA_LIB_PATH) -lcudart -lcufft
      CCFLAGS   := -arch $(OS_ARCH) 
else
  ifeq ($(OS_SIZE),32)
      LDFLAGS   := -L$(CUDA_LIB_PATH) -lcudart -lcufft
      CCFLAGS   := -m32
  else
      LDFLAGS   := -L$(CUDA_LIB_PATH)64 -lcudart -lcufft
      CCFLAGS   := -m64
  endif
endif

# OS-architecture specific flags
ifeq ($(OS_SIZE),32)
      NVCCFLAGS := -m32
else
      NVCCFLAGS := -m64
endif

# OpenGL specific libraries 
#ifneq ($(DARWIN),)
    # Mac OSX specific libraries and paths to include
    #LIBPATH_OPENGL  := -L../../common/lib/$(OSLOWER) -L/System/Library/Frameworks/OpenGL.framework/Libraries -framework GLUT -lGL -lGLU ../../common/lib/$(OSLOWER)/libGLEW.a
#else
    # Linux specific libraries and paths to include
    #LIBPATH_OPENGL  := -L../../common/lib/$(OSLOWER)/$(OS_ARCH) -L/usr/X11R6/lib -lGL -lGLU -lX11 -lXi -lXmu -lglut -lGLEW 
#endif

# Debug build flags
ifeq ($(dbg),1)
      CCFLAGS   += -g
      NVCCFLAGS += -g -G
      TARGET    := debug
else
      TARGET    := release
endif


# Common includes and paths for CUDA
#INCLUDES      := -I$(CUDA_INC_PATH)  -I. -I.. -I../../common/inc -I../../../shared/inc
INCLUDES      := -I$(CUDA_INC_PATH) 
#LDFLAGS       += $(LIBPATH_OPENGL)
LDFLAGS       += -lboost_filesystem -lboost_system


# Target rules
all: build tags todo

build: particles

particleSystem_cu.o: particleSystem_cuda.cu particles_kernel_impl.cuh
	$(NVCC) $(NVCCFLAGS) $(EXTRA_NVCCFLAGS) $(DFLAGS) $(GENCODE_FLAGS) $(INCLUDES) -o $@ -c $<

particles.o: particles.cpp particleSystem.h
	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(DFLAGS) $(INCLUDES) -o $@ -c $<

particleSystem.o: particleSystem.cpp particleSystem.h particleSystem.cuh particles_kernel.cuh
	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(DFLAGS) $(INCLUDES) -o $@ -c $<

#render_particles.o: render_particles.cpp
#	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(INCLUDES) -o $@ -c $<

#shaders.o: shaders.cpp
#	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(INCLUDES) -o $@ -c $<

error_analysis.o: error_analysis.cpp error_analysis.hpp
	$(GCC) $(CCFLAGS) $(EXTRA_CCFLAGS) $(DFLAGS) $(INCLUDES) -o $@ -c $<

#particles: particles.o particleSystem_cu.o particleSystem.o render_particles.o shaders.o
particles: particles.o particleSystem_cu.o particleSystem.o error_analysis.o
	$(GCC) $(CCFLAGS) -o $@ $+ $(LDFLAGS) $(EXTRA_LDFLAGS)

run: build
	./particles

clean:
	rm -f particles *.o

tags: $(shell find . -name '*.[ch]*') $(shell find ../cuda_helper -name '*.[ch]*')
	 ctags --langmap=c++:.cu.cuh $^

todo: todo.txt
todo.txt: $(shell find . -name '*.[ch]*') $(shell find ../cuda_helper -name '*.[ch]*')
	grep -n TODO $^ > todo.txt

.PHONY: all build run clean todo
