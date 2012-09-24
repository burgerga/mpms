//TODO see if includes are really neccessary
#include <stdlib.h>
#include <cstdlib>
#include <cstdio>
#include <algorithm>

#include <cuda_runtime.h>

#include "particleSystem.h"

//TODO is this needed?
#define GRID_SIZE 64
#define NUM_PARTICLES 1024
#define NUM_ITER 1000
#define TIMESTEP 0.003f

uint numParticles = 0;
uint3 gridSize;
int numIterations = 0; //run until exit
float deltaTime;

ParticleSystem *psystem = NULL;

extern "C" void cudaInit(int cmdArgDevice);
//extern "C" void copyArrayFromDevice(void *host, const void *device, unsigned int vbo, int size);

//initialize particle system
void initParticleSystem(int numParticles, uint3 gridSize) {
	psystem = new ParticleSystem(numParticles, gridSize);
	psystem->resetPos(ParticleSystem::CONFIG_GRID);
}

//TODO see if defined multiple times
inline float frand() {
	return rand() / (float) RAND_MAX;
}
	
/*
 * MAIN
 */
int main(int argc, char **argv) {
	printf("%s Starting...\n",argv[0]);

	numParticles = NUM_PARTICLES;
	//TODO set appropiately
	uint gridDim = GRID_SIZE;
	numIterations = NUM_ITER;
	deltaTime = TIMESTEP;

	//TODO read parameters
	gridSize.x = gridSize.y = gridSize.z = gridDim;
	printf("grid: %d x %d x %d = %d cells\n", gridSize.x, gridSize.y, gridSize.z, gridSize.x*gridSize.y*gridSize.z);
	printf("particles: %d\n", numParticles);

	//setup cuda device
	printf("Initializing CUDA...\n");
	//TODO detect commandline parameter
	cudaInit(-1);
	
	//initializing particle system
	printf("Initializing particle system...\n");
	initParticleSystem(numParticles, gridSize);

	//TODO start loop
	printf("Starting simulation...\n");
	psystem->startMDSimulation(numIterations, ParticleSystem::NBODY, deltaTime);

	//clean up
	printf("Cleaning up...\n");
	if(psystem) delete psystem;

	cudaDeviceReset();
	printf("Exiting...\n");
	return EXIT_SUCCESS;
}
