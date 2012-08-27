
TARGET=matrixprod-lapack

OPT=$(shell test $$(uname -m) == "x86_64" && echo /opt64 || echo /opt )

CFLAGS=-I${OPT}/lapack/include -I. -Wall -g
LDFLAGS=-lm -L ${OPT}/lapack -llapack -lblas -ltmglib -lgfortran
#LDFLAGS=-lm -L ${OPT}/clapack -llapack -lblas -ltmglib -lf2c # using CLAPACK

all: Makefile
	$(CC) $(CFLAGS) $(TARGET).c -o $(TARGET) $(LDFLAGS)

clean:
	rm -f core *~ *.o
