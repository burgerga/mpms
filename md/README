CUDA code for master thesis

To understand the code have a look at the introduction in the CUDA programming Guide which is in the cuda_docs directory.
Also chapter 2 about the programming model might be useful

The main cuda code is in md_cuda.cu, you can ignore the rest of the files if you just want to see what is going on.
To compile, just run 'make', if you want the seed for the rng to be randomized compile with 'make release'.
NB compiling and running can only be done on a cuda enabled computer (i hope to change this in a later version).
NB in the code there is a bool called gpu, you can use it to switch between cpu and gpu (this will also be changed in a later version)

the parameters for the simulation are defined in params.cfg, what these do you can see by running ./md_cuda --help which also gives information about some cli parameters

Most of the code is written using thrust, for thrust excellent information is available in the thrust_docs directory

