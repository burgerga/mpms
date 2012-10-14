all: sort

sort : sort.cu
	nvcc -O3 $< -o $@

clean:
	rm sort

.PHONY: all clean
