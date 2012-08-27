# Hacked together from the Nvidia makefiles and common.mk
# Stripped a lot of "rubbish" and force source, object and target to
# be simply in the current dir.
#
# Kees Lemmens, Oct 2008, Sept 2010

# Add source files here
TARGET	:= cuda-deviceinfo
CUFILES	:= $(TARGET).cu

DEBUG := 1
USEGLLIB := 0
USECUDPP := 0
USECUBLAS := 0
USECUFFT := 0

# Use @ here to suppress all output :
# VERBOSE := @
VERBOSE :=

all : $(TARGET)

include ../Common/common.mk  # gory stuff with the compiler settings and rules

$(TARGET): $(OBJS) Makefile
	$(VERBOSE)$(LINKLINE)
	@sleep 0.5 # avoid minor clock skews on	NFS systems

clean : tidy
	$(VERBOSE)rm -f $(OBJS)
	$(VERBOSE)rm -f $(TARGET) $(TARGET:=.linkinfo)

