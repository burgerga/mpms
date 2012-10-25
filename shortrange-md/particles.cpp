//TODO see if includes are really neccessary
#include <stdlib.h>
#include <cstdlib>
#include <cstdio>
#include <algorithm>

#include "particleSystem.h"
#include "../cuda_helper/cutil_math.h"

//TODO read in parameters
#define NUM_PARTICLES 1000
#define NUM_EQUILIBRATION 0
#define NUM_ITER 1000
//#define TIMESTEP 0.003f
#define TIMESTEP 0.1f
#define DENSITY 0.8f
#define TEMP 2.0f
#define OUTDIR "out"
#define CUTOFF 2.5

uint numParticles;
int numEquilibrations; 
int numIterations;
float deltaTime;
float density;
float temperature;
float cutoff;
std::string outdir;

ParticleSystem *psystem = NULL;

extern "C" void cudaInit(int cmdArgDevice);
extern "C" bool checkDeviceCapabilities(int major, int minor);

int main(int argc, char **argv) {
	printf("%s Starting...\n",argv[0]);
	if(argc < 4) {
		printf("error: too few arguments\n");
		return EXIT_FAILURE;
	}

	numParticles = NUM_PARTICLES;
	//TODO set appropiately
	numEquilibrations = NUM_EQUILIBRATION;
	numIterations = NUM_ITER;
	deltaTime = TIMESTEP;
	density = DENSITY;
	temperature = TEMP;
	cutoff = CUTOFF;
	outdir = OUTDIR;
	//bool bNbody = true;
	bool bNbody = false;
	int device = -1;

	//TODO more dirty
	device = atoi(argv[1]);
	density = atof(argv[2]);
	numParticles = atoi(argv[3]);

	//setup cuda device
	printf("Initializing CUDA...\n");
	//TODO detect commandline parameter
	cudaInit(device);

        // If the GPU does not meet SM2.0 capabilities, we will quit
	int desiredCCMajor = 2;
	int desiredCCMinor = 0;
        if (!checkDeviceCapabilities(desiredCCMajor,desiredCCMinor)) {
		return EXIT_FAILURE;	
	}
	
	//initializing particle system
	printf("Initializing particle system...\n");
	//set boxSize
	float3 boxSize = make_float3(powf(numParticles/density, 1.0f/3.0f));
	uint3 gridSize;
	if(bNbody) { //nbody
		//TODO cubic!
		cutoff = boxSize.x /2.0f;
		gridSize = make_uint3(0);
	} else { //celllists
		uint idealGridDim = (uint) (boxSize.x / cutoff);
		printf("ideal grid dim: %d\n", idealGridDim);
		uint gridDim = 4;
		if(idealGridDim < gridDim) {
			printf("system too small for celllists\n");
			return EXIT_FAILURE;
		}
		while(gridDim <= idealGridDim) gridDim *= 2;
		gridDim /= 2;
		printf("usable grid dim: %d\n", gridDim);
		gridSize = make_uint3(gridDim);
	}

	psystem = new ParticleSystem(numParticles, gridSize, boxSize, temperature, outdir, cutoff);
	psystem->resetPos(ParticleSystem::CONFIG_GRID);

	printf("Starting simulation...\n");
	if(bNbody) { //nbody
		psystem->startMDSimulation(numEquilibrations, numIterations, ParticleSystem::NBODY, deltaTime);
	} else { //celllists
		//TODO temp 
		//float ndensity = 0.6;
		//float3 nboxSize = make_float3(powf(numParticles/ndensity, 1.0f/3.0f));
		//TODO cubic
		//float scalefactor = nboxSize.x / boxSize.x;
		//psystem->scaleBox(ParticleSystem::CELLLIST, scalefactor, numParticles);
		//psystem->startMDSimulation(numEquilibrations, numIterations, ParticleSystem::CELLLIST, deltaTime);
		psystem->startMCSimulation(numEquilibrations, numIterations, ParticleSystem::CELLLIST, deltaTime);
	}
	//clean up
	printf("Cleaning up...\n");
	if(psystem) delete psystem;

	cudaDeviceReset();
	printf("Exiting...\n");
	return EXIT_SUCCESS;
}
