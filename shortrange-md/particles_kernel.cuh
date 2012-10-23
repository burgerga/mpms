#pragma once
#ifndef PARTICLES_KERNEL_H
#define PARTICLES_KERNEL_H

#include "vector_types.h"
typedef unsigned int uint;

// simulation parameters
struct SimParams
{
	float particleRadius;

	uint3 gridSize;
	uint numCells;
	float3 worldOrigin;
	float3 cellSize;

	float temperature;

	uint numBodies;
	float3 boxSize;
	float cutoff;
	float potentialCorrection;
};

#endif
