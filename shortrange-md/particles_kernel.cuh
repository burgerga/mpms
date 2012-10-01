/*
 * nvidia stuf
 */
#pragma once
#ifndef PARTICLES_KERNEL_H
#define PARTICLES_KERNEL_H

//TODO vector types?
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
    uint maxParticlesPerCell;
	float3 boxSize;
	float cutoff;
};

#endif
