CUDA code by Gerhard Burger for his Master Thesis

What is in each folder (each folder contains its own readme):

md: old code, only nbody and lj cpu. all code is in a single file, a bit messy
shortrange-md: new code, both nbody and cell list. proper seperation of interface and implementation. If the previous sentence confuses you, please refresh your knowledge of c++ :P. is a bit slower than md, but compiles much faster.
cuda_helper: some general cuda functions, partly ripped from the cutil library in the samples
cuda_docs: some information about cuda, including the programming guide
thrust_docs: some information about thrust, including some examples. more extensive documentation online.
