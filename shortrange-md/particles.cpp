//TODO see if includes are really neccessary
#include <stdlib.h>
#include <cstdlib>
#include <cstdio>
#include <algorithm>

#include "particleSystem.h"
#include "../cuda_helper/cutil_math.h"

//TODO read in parameters
#define NUM_PARTICLES 1000
#define NUM_ITER 10000
#define TIMESTEP 0.003f
#define DENSITY 0.8f
#define TEMP 2.0f
#define OUTDIR "out"
#define CUTOFF 2.5

uint numParticles = 0;
int numIterations = 0; //run until exit
float deltaTime;
float density;
float temperature;
float cutoff;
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
	numIterations = NUM_ITER;
	deltaTime = TIMESTEP;
	density = DENSITY;
	temperature = TEMP;
	cutoff = CUTOFF;
	outdir = OUTDIR;
	bool bNbody = false;

	//setup cuda device
	printf("Initializing CUDA...\n");
	//TODO detect commandline parameter
	cudaInit(-1);

	
	//initializing particle system
	printf("Initializing particle system...\n");
	//set boxSize
	float3 boxSize = make_float3(powf(numParticles/density, 1.0f/3.0f));
	uint3 gridSize;
	if(bNbody) { //nbody
		//TODO cubic!
		cutoff = boxSize.x /2.0f;
		gridSize = make_uint3(0);
	} else {
		uint idealGridDim = (uint) (boxSize.x / cutoff);
		printf("ideal grid dim: %d\n", idealGridDim);
		uint gridDim = 4;
		if(idealGridDim < gridDim) {
			printf("system too small for celllists\n");
		}
		while(gridDim <= idealGridDim) gridDim *= 2;
		gridDim /= 2;
		printf("usable grid dim: %d\n", gridDim);
		gridSize = make_uint3(gridDim);
	}

	psystem = new ParticleSystem(numParticles, gridSize, boxSize, temperature, outdir, cutoff);
	psystem->resetPos(ParticleSystem::CONFIG_GRID);

	//TODO start loop
	printf("Starting simulation...\n");
	if(bNbody) { //nbody
		psystem->startMDSimulation(numIterations, ParticleSystem::NBODY, deltaTime);
	} else { //celllists
		psystem->startMDSimulation(numIterations, ParticleSystem::CELLLIST, deltaTime);
	}
	//clean up
	printf("Cleaning up...\n");
	if(psystem) delete psystem;

	cudaDeviceReset();
	printf("Exiting...\n");
	return EXIT_SUCCESS;
}
