# Add source files here
TARGET	:= matrixprod-seq
CFILES	:= matrixprod-seq.c

DEBUG := 0
VERBOSE =

CWARN_FLAGS := -Wall \
-Wstrict-prototypes \
	-Wnested-externs \
	-Wcast-align \
	-Wall \
	-Wmain \

CFLAGS    += $(CWARN_FLAGS) -O3 -DDEBUG=$(DEBUG) # -g
# Use this to force float computations on the FPU, making any comparisons 
# with the GPU easier as the results should be then more or less equal.
# NOTE Feb 2010 : these flags only seem to make a difference on a 32-bit
# Linux system !!
CFLAGS    += -fsingle-precision-constant -ffloat-store

# This is for the Google Profile Tools :
#LDFLAGS=-L/opt/google-perftools/lib -lprofiler

################################################################################
# Set up object files
################################################################################

OBJS +=  $(patsubst %.c,%.o,$(notdir $(CFILES)))

################################################################################
# Rules
################################################################################
%.o : %.c
	$(VERBOSE)$(CC) $(CFLAGS) -o $@ -c $<

$(TARGET): $(OBJS) Makefile
	$(VERBOSE)$(CC) $(OBJS) -o $(TARGET) $(LDFLAGS)
	@sleep 0.5 # avoid minor clock skews on NFS systems

tidy :
	@find | egrep "#" | xargs rm -f
	@find | egrep "\~" | xargs rm -f

clean : tidy
	$(VERBOSE)rm -f $(OBJS)
	$(VERBOSE)rm -f $(TARGET)
	$(VERBOSE)rm -f core*

