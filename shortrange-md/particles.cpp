//TODO see if includes are really neccessary
#include <stdlib.h>
#include <cstdlib>
#include <cstdio>
#include <algorithm>

#include "particleSystem.h"
#include "../cuda_helper/cutil_math.h"

//TODO is this needed?
#define GRID_SIZE 64
#define NUM_PARTICLES 1024
#define NUM_ITER 1000
#define TIMESTEP 0.003f
#define DENSITY 0.8f
#define TEMP 2.0f
#define OUTDIR "out"

uint numParticles = 0;
uint3 gridSize;
int numIterations = 0; //run until exit
float deltaTime;
float density;
float temperature;
std::string outdir;

ParticleSystem *psystem = NULL;

extern "C" void cudaInit(int cmdArgDevice);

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
	density = DENSITY;
	temperature = TEMP;
	outdir = OUTDIR;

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
	//set boxSize
	float3 boxSize = make_float3(powf(numParticles/density, 1.0f/3.0f));
	psystem = new ParticleSystem(numParticles, gridSize, boxSize, temperature, outdir);
	psystem->resetPos(ParticleSystem::CONFIG_GRID);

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
