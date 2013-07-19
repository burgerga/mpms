CUDA code by Gerhard Burger for his Master Thesis

The main stuff:
- shortrange-md: new cuda code, both nbody and cell list.
- cuda_helper: some general cuda functions, partly ripped from the cutil library in the samples
- doxygen: documentation for shortrange-md and cuda-helper. Please run `make` in the doxygen folder to build the documentation (both latex and html)

Extra stuff:
- cuda_docs: some information about cuda, including the programming guide
- thrust_docs: some information about thrust, including some examples. more extensive documentation online.

Old stuff:
- md: old code, only nbody and lj cpu. all code is in a single file, a bit messy
