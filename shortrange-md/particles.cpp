//TODO see if includes are really neccessary
#include <stdlib.h>
#include <cstdlib>
#include <cstdio>
#include <algorithm>

#include "particleSystem.h"

//TODO is this needed?
#define GRID_SIZE 64
#define NUM_PARTICLES 1024

uint numParticles = 0;
uint3 gridSize;
int numIterations = 0; //run until exit

float timestep = 0.5f;
int iterations = 1;

ParticleSystem *psystem = NULL;

extern "C" void cudaInit(int argc, char **argv);
extern "C" void copyArrayFromDevice(void *host, const void *device, unsigned int vbo, int size);

//initialize particle system
void initParticleSystem(int numParticles, uint3 gridSize) {
	psystem = new ParticleSystem(numParticles, gridSize);
	
	
