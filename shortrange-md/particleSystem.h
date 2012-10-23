/*
 * 'Borrowed' from cuda particles sample
 * Copyright NVIDIA
 */
#pragma once
#ifndef __PARTICLESYSTEM_H__
#define __PARTICLESYSTEM_H__

#include <vector_functions.h>
#include <string>

#include "particles_kernel.cuh"
#include "boost_rng.hpp"

class ParticleSystem {
public:
	ParticleSystem(uint numParticles, uint3 gridSize, float3 boxSize, float temperature, std::string outdir, float cutoff);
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

	void startMDSimulation(uint equilibration, uint iterations, SimulationMode mode, float deltaTime);
	void startMCSimulation(uint equilibration, uint iterations, SimulationMode mode, float deltaTime);
	void MDstep(SimulationMode mode, float deltaTime);
	void scaleBox(SimulationMode mode, float density, uint numParticles);
	
	void resetPos(ParticleConfig config);
	void resetVel();
	
	float *getArray(ParticleArray array);
	void setArray(ParticleArray array, const float *data, int start, int count);
	
	int getNumParticles() const {
		return m_numParticles;
	}
	
	void dumpGrid();
	void dumpParticles(uint start, uint count);
	void writeForGL();
	
	uint3 getGridSize() {
		return m_params.gridSize;
	}
	
	//not sure
	float3 getWorldOrigin() {
		return m_params.worldOrigin;
	}
	
	float3 getCellSize() {
		return m_params.cellSize;
	}
	
protected: //methods
	
	void _initialize(uint numParticles);
	void _finalize();

	void initGrid(uint *size, float spacing, uint numParticles);

protected: //data
	
	bool m_bInitialized;
	uint m_numParticles;

	//CPU Data
	float *m_hPos;
	float *m_hVel;
	float *m_hAcc;
	
	//CPU Data (for dumping)
	uint *m_hParticleHash;
	uint *m_hCellStart;
	uint *m_hCellEnd;

	//GPU data
	float *m_dPos;
	float *m_dVel;
	float *m_dAcc;

	float *m_dSortedPos;

	float *m_dKineticEnergy; 
	float *m_dPotentialEnergy; 
	float *m_dVirial;

	//grid data for sorting method
	uint *m_dGridParticleHash;
	uint *m_dGridParticleIndex;
	uint *m_dCellStart;
	uint *m_dCellEnd;

	//params
	SimParams m_params;
	uint3 m_gridSize;
	float3 m_boxSize;
	uint m_numGridCells;
	float m_temperature;
	std::string m_outdir;
	float m_cutoff;
	float m_pressureCorrection;
	float m_potentialEnergyCorrection;
	float m_density;

	//variables
	float m_instantTemperature;
	float m_virial;
	float m_potentialEnergy;
	float m_kineticEnergy;
	float m_pressure;

	BoostRNG m_rng;

};

#endif // __PARTICLESYSTEM_H__
