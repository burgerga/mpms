/*
 * NVIDIA stuff
 */

#include "particleSystem.h"
#include "particleSystem.cuh"
#include "particles_kernel.cuh"

#include "../cuda_helper/cutil_math.h"
//#include "../cuda_helper/cuda_util.cuh"

//TODO look for alternatives
#include <assert.h>
#include <math.h>
#include <memory.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <string.h>

#ifndef PI_F
#define PI_F 3.141592654f
#endif

ParticleSystem::ParticleSystem(uint numParticles, uint3 gridSize) :
	ps_bInitialized(false),
	ps_numParticles(numParticles),
	//TODO look if host memory is necessary
	ps_dPos(0),
	ps_dVel(0),
	ps_dAcc(0),
	ps_hPos(0),
	ps_hVel(0),
	ps_hAcc(0),
	ps_gridSize(gridSize),
	ps_solverIterations(1)
{
	ps_numGridCells = ps_gridSize.x * ps_gridSize.y * ps_gridSize.z;	
	//float3 worldSize = make_float3(2.0f, 2.0f, 2.0f);

	//TODO
	ps_gridSortBits = 18; //increase for larger grids
	
	//set simulation parameters
	ps_params.gridSize = ps_gridSize;
	ps_params.numCells = ps_numGridCells;
	ps_params.numBodies = ps_numParticles;
	
	//colliderstuff?
	
	ps_params.worldOrigin = make_float3(-1.0f);
	//TODO set cellSize
	float cellSize = 1.0f;
	ps_params.cellSize = make_float3(cellSize);

	_initialize(numParticles);
}

ParticleSystem::~ParticleSystem() {
	_finalize();
	ps_numParticles = 0;
}

void ParticleSystem::_initialize(uint numParticles) {
	assert(!ps_bInitialized);

	//TODO seed random number generator
	srand(1973);

	ps_numParticles = numParticles;
	unsigned int memSize = sizeof(float)*4*ps_numParticles;

	//allocate host storage
	//TODO check if needed
	ps_hPos = new float[ps_numParticles*4];
	ps_hVel = new float[ps_numParticles*4];
	ps_hAcc = new float[ps_numParticles*4];
	memset(ps_hPos, 0, memSize);
	memset(ps_hVel, 0, memSize);
	memset(ps_hAcc, 0, memSize);
	
	ps_hCellStart = new uint[ps_numGridCells];
	memset(ps_hCellStart, 0, ps_numGridCells*sizeof(uint));

	ps_hCellEnd = new uint[ps_numGridCells];
	memset(ps_hCellEnd, 0, ps_numGridCells*sizeof(uint));
	
	//allocate GPU data
	allocateDeviceArray((void **)&ps_dPos, memSize);
	allocateDeviceArray((void **)&ps_dVel, memSize);
	allocateDeviceArray((void **)&ps_dAcc, memSize);

	allocateDeviceArray((void **)&ps_dSortedPos, memSize);
	allocateDeviceArray((void **)&ps_dSortedVel, memSize);
	allocateDeviceArray((void **)&ps_dSortedAcc, memSize);

	allocateDeviceArray((void **)&ps_dGridParticleHash, ps_numParticles*sizeof(uint));
	allocateDeviceArray((void **)&ps_dGridParticleIndex, ps_numParticles*sizeof(uint));

	allocateDeviceArray((void **)&ps_dCellStart, ps_numGridCells*sizeof(uint));
	allocateDeviceArray((void **)&ps_dCellEnd, ps_numGridCells*sizeof(uint));

	setParameters(&ps_params);

	ps_bInitialized = true;
}

void ParticleSystem::_finalize() {
	assert(ps_bInitialized);
	
	delete [] ps_hPos;
	delete [] ps_hVel;
	delete [] ps_hAcc;
	delete [] ps_hCellStart;
	delete [] ps_hCellEnd;

	
	freeDeviceArray(ps_dPos);	
	freeDeviceArray(ps_dVel);	
	freeDeviceArray(ps_dAcc);	
	freeDeviceArray(ps_dSortedPos);	
	freeDeviceArray(ps_dSortedVel);	
	freeDeviceArray(ps_dSortedAcc);	

	freeDeviceArray(ps_dGridParticleHash);
	freeDeviceArray(ps_dGridParticleIndex);
	freeDeviceArray(ps_dCellStart);
	freeDeviceArray(ps_dCellEnd);
}

//TODO see if deltaTime can be a parameter
void ParticleSystem::startMDSimulation(uint iterations, SimulationMode mode, float deltaTime) {
	assert(ps_bInitialized);
	switch(mode) {
		case NBODY:
		{
			printf("Running MD simulation using nbody approach...\n");
			break;
		}
		case CELLLIST:
		{
			printf("Starting MD simulation using celllist approach...\n");
			break;
		}
	}
	for(uint i = 1; i < iterations+1; ++i) {
		if(i%(iterations/10) == 0) printf("%i/%i\n",i,iterations);
		MDstep(mode, deltaTime);
	}
}

void ParticleSystem::MDstep(SimulationMode mode, float deltaTime) {
	assert(ps_bInitialized);

	//integrate1
	integrateSystem1( ps_dPos, ps_dVel, ps_dAcc, deltaTime, ps_numParticles );

	//compute acceleration
	switch(mode) {
		case NBODY:
		{
			accelerateNBody(ps_dPos, ps_dAcc, ps_numParticles);
			break;
		}
		case CELLLIST:
		{
			printf("Celllists not yet supported\n");
			exit(EXIT_FAILURE);
		}
	}

	//integrate2
	integrateSystem2( ps_dVel, ps_dAcc, deltaTime, ps_numParticles );
}


void ParticleSystem::update(float deltaTime) {
	assert(ps_bInitialized);


	//TODO check
	calcHash(
		ps_dGridParticleHash,
		ps_dGridParticleIndex,
		ps_dPos,
		ps_numParticles);

	//sort particles based on hash
	sortParticles(ps_dGridParticleHash, ps_dGridParticleIndex, ps_numParticles);

	//reorder particle arrays into sorted order and 
	//find start and end of each cell
	reorderDataAndFindCellStart(
		ps_dCellStart,
		ps_dCellEnd,
		ps_dSortedPos,
		ps_dSortedVel,
		ps_dSortedAcc,
		ps_dGridParticleHash,
		ps_dGridParticleIndex,
		ps_dPos,
		ps_dVel,
		ps_dAcc,
		ps_numParticles,
		ps_numGridCells);

	//TODO calculate forces

	//TODO integrate2

}

void ParticleSystem::dumpGrid() {
	//dump grid information
	copyArrayFromDevice(ps_hCellStart, ps_dCellStart, ps_numGridCells*sizeof(uint));
	copyArrayFromDevice(ps_hCellEnd, ps_dCellEnd, ps_numGridCells*sizeof(uint));
	uint maxCellSize = 0;

	for( uint i = 0; i < ps_numGridCells; ++i) {
		if (ps_hCellStart[i] != 0xffffffff) {
			uint cellSize = ps_hCellEnd[i] - ps_hCellStart[i];
			//printf("cell: %d, %d particles\n", i, cellSize);
			if(cellSize > maxCellSize) maxCellSize = cellSize;
		}
	}
	
	printf("maximum particles per cell = %d\n", maxCellSize);
}

void ParticleSystem::dumpParticles(uint start, uint count) {
	//debug
	copyArrayFromDevice(ps_hPos, ps_dPos, count*4*sizeof(float));
	copyArrayFromDevice(ps_hVel, ps_dVel, count*4*sizeof(float));
	copyArrayFromDevice(ps_hAcc, ps_dAcc, count*4*sizeof(float));
	
	for( uint i = start; i < start+count; ++i) {
		//printf("%d: ", i);
		printf("pos: (%.4f, %.4f, %.4f, %.4f)\n", ps_hPos[i*4+0], ps_hPos[i*4+1], ps_hPos[i*4+2], ps_hPos[i*4+3]);
		printf("vel: (%.4f, %.4f, %.4f, %.4f)\n", ps_hVel[i*4+0], ps_hVel[i*4+1], ps_hVel[i*4+2], ps_hVel[i*4+3]);
		printf("acc: (%.4f, %.4f, %.4f, %.4f)\n", ps_hAcc[i*4+0], ps_hAcc[i*4+1], ps_hAcc[i*4+2], ps_hAcc[i*4+3]);
	}
}

float *ParticleSystem::getArray(ParticleArray array) {
	assert(ps_bInitialized);

	float *hdata = 0;
	float *ddata = 0;

	switch(array) {
		default:
		case POSITION:
			hdata = ps_hPos;
			ddata = ps_dPos;
			break;
		case VELOCITY:
			hdata = ps_hVel;
			ddata = ps_dVel;
			break;
		case ACCELERATION:
			hdata = ps_hAcc;
			ddata = ps_dAcc;
			break;
	}

	copyArrayFromDevice(hdata, ddata, ps_numParticles*4*sizeof(float));
	return hdata;
}

void ParticleSystem::setArray(ParticleArray array, const float *data, int start, int count) {
	assert(ps_bInitialized);

	switch(array) {
		default:
		case POSITION:
			copyArrayToDevice(ps_dPos, data, start*4*sizeof(float), count*4*sizeof(float));
			break;
		case VELOCITY:
			copyArrayToDevice(ps_dVel, data, start*4*sizeof(float), count*4*sizeof(float));
			break;
		case ACCELERATION:
			copyArrayToDevice(ps_dAcc, data, start*4*sizeof(float), count*4*sizeof(float));
			break;
	}
}

inline float frand() {
	//TODO use mersenne twister
	return rand() / (float) RAND_MAX;
}

void ParticleSystem::initGrid(uint *size, float spacing, uint numParticles) { 
	//TODO make right initialization

	for(uint z = 0; z<size[2]; ++z) {
		for(uint y = 0; y<size[1]; ++y) {
			for(uint x = 0; x<size[1]; ++x) {
				uint i = (z*size[1]*size[0]) + (y*size[0]) + x;
				if(i < numParticles) {
					//TODO see proper spacings
					ps_hPos[i*4+0] = spacing * x;	
					ps_hPos[i*4+1] = spacing * y;	
					ps_hPos[i*4+2] = spacing * z;	
					ps_hPos[i*4+3] = 1.0f; //TODO is radius!

					//TODO use gausssian
					ps_hVel[i*4+0] = 0.0f;	
					ps_hVel[i*4+1] = 0.0f;	
					ps_hVel[i*4+2] = 0.0f;	
					ps_hVel[i*4+3] = 0.0f;	
				}
			}
		}
	}
}

void ParticleSystem::resetPos(ParticleConfig config) {
	switch(config) {
		default:
		case CONFIG_GRID:
		{
			//TODO determine grid size
			uint s = (int) ceilf(powf((float) ps_numParticles, 1.0f/ 3.0f));
			//TODO square grid?
			uint gridSize[3];
			gridSize[0] = gridSize[1] = gridSize[2] = s;
			//TODO determine spacing
			float spacing = 1.0f;
			initGrid(gridSize, spacing, ps_numParticles);
			break;
		}
		case CONFIG_RANDOM:
		{
			int p = 0;
			for(uint i = 0; i < ps_numParticles; ++i) {
				ps_hPos[p++] = frand();
				ps_hPos[p++] = frand();
				ps_hPos[p++] = frand();
				ps_hPos[p++] = 1.0f; //radius
			}
			break;
		}
	}
	setArray(POSITION, ps_hPos, 0, ps_numParticles);
	resetVel();
	
}

void ParticleSystem::resetVel() {
	//TODO properly store kinetic energy somewhere
	float kinEnergy;
	int p = 0;
	float sumVel[3] = {0.0f, 0.0f, 0.0f};
	for(uint i = 0; i < ps_numParticles; ++i) {	
		//TODO change to gaussian
		ps_hVel[p] = frand();
		sumVel[0] += ps_hVel[p++];
		ps_hVel[p] = frand();
		sumVel[1] += ps_hVel[p++];
		ps_hVel[p] = frand();
		sumVel[2] += ps_hVel[p++];
		ps_hVel[p++] = 1.0f;
	}
	//calculate velocity center of mass
	sumVel[0] /= ps_numParticles;
	sumVel[1] /= ps_numParticles;
	sumVel[2] /= ps_numParticles;

	//set velocity center of mass to zero and compute kinetic energy
	kinEnergy = 0.0f;
	for( uint i = 0; i < ps_numParticles; ++i) {
		uint ii = 4*i;
		ps_hVel[ii+0] -= sumVel[0];
		ps_hVel[ii+1] -= sumVel[1];
		ps_hVel[ii+2] -= sumVel[2];
		kinEnergy += ps_hVel[ii]*ps_hVel[ii]+ps_hVel[ii+1]*ps_hVel[ii+1]+ps_hVel[ii+2]*ps_hVel[ii+2];
	}
	kinEnergy /= 2.0f;
	//compute instanteneous temperature
	float instaTemp = kinEnergy/ps_numParticles * 2.0f / 3.0f;
	//compute scalefactor needed to get the desired temperature
	float scaleFactor = sqrtf(ps_params.temperature/instaTemp);
	kinEnergy = 0.0f;
	for( uint i = 0; i < ps_numParticles; ++i) {
		uint ii = 4*i;
		ps_hVel[ii+0] *= scaleFactor;
		ps_hVel[ii+1] *= scaleFactor;
		ps_hVel[ii+2] *= scaleFactor;
		//TODO this can be done more efficiently I think
		kinEnergy += ps_hVel[ii]*ps_hVel[ii]+ps_hVel[ii+1]*ps_hVel[ii+1]+ps_hVel[ii+2]*ps_hVel[ii+2];
	}
	setArray( VELOCITY, ps_hVel, 0, ps_numParticles);
}


