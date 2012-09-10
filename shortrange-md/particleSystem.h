/*
 * 'Borrowed' from cuda particles sample
 * Copyright NVIDIA
 */

#ifndef __PARTICLESYSTEM_H__
#define __PARTICLESYSTEM_H__

class ParticleSystem {
	public:
		ParticleSystem(uint numParticles, uint3 gridSize);
		~ParticleSystem();

		enum ParticleArray {
			POSITION,
			VELOCITY,
			ACCELERATION,
		};
		
		void update(float deltaTime);
		
		float *getArray(ParticleArray array);
		void setArray(ParticleArray array, const float *data, uinst start, uint count);
		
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
