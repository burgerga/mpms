# Hacked together from the Nvidia makefiles and common.mk
# Stripped a lot of "rubbish" and force source, object and target to
# be simply in the current dir.
#
# Kees Lemmens, Mar 2009

# Add source files here

TARGETS := multiply1 multiply2 multiply3
CUFILES	:= $(TARGETS:=.cu)

DEBUG := 0
USEGLLIB := 0
USECUDPP := 0
USECUBLAS := 0
USECUFFT := 0

# Use @ here to suppress all output :
# VERBOSE := @
VERBOSE :=

all : $(TARGETS)

include ../Common/common.mk  # gory stuff with the compiler settings and rules

# This is for more efficient use of the printf buffer on arch 1.1 or up !
# NVCCFLAGS += -arch=sm_11

$(TARGETS) : $(OBJS) Makefile
	$(VERBOSE)for name in $(TARGETS); \
	do \
	   $(LINK) -o $$name $$name.cu_o $(LIB);\
	   usleep 500000 # avoid minor clock skews on NFS systems ;\
	done;

clean : tidy
	$(VERBOSE)rm -f $(OBJS) $(TARGETS:=.cu_o) $(TARGETS:=.linkinfo)
	$(VERBOSE)rm -f $(TARGETS)
	rsync -av multiply2.cu multiply3.cu
