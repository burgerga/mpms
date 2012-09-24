/*
 * 'Borrowed' from cuda particles sample
 * Copyright NVIDIA
 */
#pragma once
#ifndef __PARTICLESYSTEM_H__
#define __PARTICLESYSTEM_H__

#include <vector_functions.h>

#include "particles_kernel.cuh"

class ParticleSystem {
public:
	ParticleSystem(uint numParticles, uint3 gridSize);
	~ParticleSystem();

	enum ParticleConfig {
		CONFIG_RANDOM,
		CONFIG_GRID,
	};

	enum ParticleArray {
		POSITION,
		VELOCITY,
		ACCELERATION,
	};

	enum SimulationMode {
		NBODY,
		CELLLIST,
	};

	void startMDSimulation(uint iterations, SimulationMode mode, float deltaTime);
	void MDstep(SimulationMode mode, float deltaTime);
	
	void update(float deltaTime);
	void resetPos(ParticleConfig config);
	void resetVel();
	
	float *getArray(ParticleArray array);
	void setArray(ParticleArray array, const float *data, int start, int count);
	
	int getNumParticles() const {
		return ps_numParticles;
	}
	
	void dumpGrid();
	void dumpParticles(uint start, uint count);
	
	void setIterations(uint i) {
		ps_solverIterations = i;
	}

	uint3 getGridSize() {
		return ps_params.gridSize;
	}
	
	//not sure
	float3 getWorldOrigin() {
		return ps_params.worldOrigin;
	}
	
	float3 getCellSize() {
		return ps_params.cellSize;
	}
	
protected: //methods
	
	ParticleSystem() {}
	void _initialize(uint numParticles);
	void _finalize();

	void initGrid(uint *size, float spacing, uint numParticles);

protected: //data
	
	bool ps_bInitialized;
	uint ps_numParticles;

	//CPU Data
	float *ps_hPos;
	float *ps_hVel;
	float *ps_hAcc;
	
	//not sure
	uint *ps_hParticleHash;
	uint *ps_hCellStart;
	uint *ps_hCellEnd;

	//GPU data
	float *ps_dPos;
	float *ps_dVel;
	float *ps_dAcc;

	float *ps_dSortedPos;
	float *ps_dSortedVel;
	float *ps_dSortedAcc;

	//grid data for sorting method
	uint *ps_dGridParticleHash;
	uint *ps_dGridParticleIndex;
	uint *ps_dCellStart;
	uint *ps_dCellEnd;

	uint ps_gridSortBits;

	//params
	SimParams ps_params;
	uint3 ps_gridSize;
	uint ps_numGridCells;

	uint ps_solverIterations;
};

#endif // __PARTICLESYSTEM_H__
