all: add

add : add.cu
	nvcc -O3 $< -o $@

clean:
	rm add

.PHONY: all clean
