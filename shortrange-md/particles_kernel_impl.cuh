#pragma once
#ifndef _PARTICLES_KERNEL_H_
#define _PARTICLES_KERNEL_H_

#include <stdio.h>
#include <math.h>
#include "particles_kernel.cuh"
#include "assert.h"

#include "../cuda_helper/cutil_math.h"

// simulation parameters in constant memory
__constant__ SimParams params;

/*
 * functor that does the first integration step
 * a functor is an object that can be used as function by overloading the operator()
 * the benefit of a functor is that you can initialize using a constructor 
 * and can be passed around so that you can use it in the algorithmic functions such as for_each
 */
struct VelocityVerlet1_functor{
	float _dt;
	float3 _boxSize;
	//constructor
	__host__ __device__ VelocityVerlet1_functor(float dt, float3 boxSize) : _dt(dt), _boxSize(boxSize) {}
	//the actual function
	//the function is templated to allow for any tuple
	template <typename tuple> __host__ __device__ void operator()(tuple t){
		//extract tuple
		//get position from tuple
		//TODO is the volatile really needed?
		volatile float4 x4 = thrust::get<0>(t);
		//get velocity from tuple
		volatile float4 v4 = thrust::get<1>(t);
		//get acceleration from tuple
		volatile float4 a4 = thrust::get<2>(t);
		//convert float4 to float3
		float3 x3 = make_float3(x4.x, x4.y, x4.z);
		float3 v3 = make_float3(v4.x, v4.y, v4.z);
		float3 a3 = make_float3(a4.x, a4.y, a4.z);
		//first velocity verlet integration step:  x = x + v*dt + 0.5*a*dt^2
		x3 += v3 * _dt + 0.5f * a3 * _dt * _dt;
		//apply periodic boundary conditions
		if(x3.x < 0.0f)		x3.x += _boxSize.x;
		if(x3.x > _boxSize.x)	x3.x -= _boxSize.x;
		if(x3.y < 0.0f)		x3.y += _boxSize.y;
		if(x3.y > _boxSize.y)	x3.y -= _boxSize.y;
		if(x3.z < 0.0f)		x3.z += _boxSize.z;
		if(x3.z > _boxSize.z)	x3.z -= _boxSize.z;
		//update velocity:  v = v + 0.5*a*dt
		v3 += 0.5f * a3 * _dt;
		
		//store results back in tuple
		thrust::get<0>(t) = make_float4( x3, x4.w);	
		thrust::get<1>(t) = make_float4( v3, v4.w);	
	}
};

/*
 * functor for the second integration step
 * for explanation see the VelocityVerlet1_functor
 */
struct VelocityVerlet2_functor{
	float _dt;
	__host__ __device__ VelocityVerlet2_functor(float dt) : _dt(dt) {}
	template <typename Tuple>
	__host__ __device__ void operator()(Tuple t){
		//extract tuple
		volatile float4 v4 = thrust::get<0>(t);
		volatile float4 a4 = thrust::get<1>(t);
		float3 v3 = make_float3(v4.x, v4.y, v4.z);
		float3 a3 = make_float3(a4.x, a4.y, a4.z);
		// v += 0.5*a*dt
		v3 += 0.5f * a3 * _dt;
		//store results
		thrust::get<0>(t) = make_float4( v3, 0.0f);	
		thrust::get<2>(t) = dot(v3,v3);	
	}
};

// calculate position in uniform grid
__device__ int3 calcGridPos(float3 p) {
    int3 gridPos;
    gridPos.x = floor((p.x - params.worldOrigin.x) / params.cellSize.x);
    gridPos.y = floor((p.y - params.worldOrigin.y) / params.cellSize.y);
    gridPos.z = floor((p.z - params.worldOrigin.z) / params.cellSize.z);
    return gridPos;
}

// calculate address in grid from position (clamping to edges)
__device__ uint calcGridHash(int3 gridPos) {
    gridPos.x = gridPos.x & (params.gridSize.x-1);  // wrap grid, assumes size is power of 2
    gridPos.y = gridPos.y & (params.gridSize.y-1);
    gridPos.z = gridPos.z & (params.gridSize.z-1);
    //return __umul24(__umul24(gridPos.z, params.gridSize.y), params.gridSize.x) + __umul24(gridPos.y, params.gridSize.x) + gridPos.x;
    return gridPos.z * params.gridSize.y * params.gridSize.x + gridPos.y * params.gridSize.x + gridPos.x;
}

// calculate grid hash value for each particle
__global__
void calcHashD(uint   *gridParticleHash,  // output
               uint   *gridParticleIndex, // output
               float4 *pos,               // input: positions
               uint    numParticles) {
    //uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
    uint index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= numParticles) return;

    volatile float4 p = pos[index];

    // get address in grid
    int3 gridPos = calcGridPos(make_float3(p.x, p.y, p.z));
    uint hash = calcGridHash(gridPos);

    // store grid hash and particle index
    gridParticleHash[index] = hash;
    gridParticleIndex[index] = index;
}

// rearrange particle data into sorted order, and find the start of each cell
// in the sorted hash array
__global__
void reorderDataAndFindCellStartD(uint   *cellStart,        // output: cell start index
                                  uint   *cellEnd,          // output: cell end index
                                  float4 *sortedPos,        // output: sorted positions
                                  uint   *gridParticleHash, // input: sorted grid hashes
                                  uint   *gridParticleIndex,// input: sorted particle indices
                                  float4 *oldPos,           // input: unsorted position array
                                  float4 *oldVel,           // input: unsorted velocity array
                                  float4 *oldAcc,           // input: unsorted velocity array
                                  uint    numParticles)
{
    extern __shared__ uint sharedHash[];    // blockSize + 1 elements
    //uint index = __umul24(blockIdx.x,blockDim.x) + threadIdx.x;
    uint index = blockIdx.x * blockDim.x + threadIdx.x;

    uint hash;

    // handle case when no. of particles not multiple of block size
    if (index < numParticles)
    {
        hash = gridParticleHash[index];

        // Load hash data into shared memory so that we can look
        // at neighboring particle's hash value without loading
        // two hash values per thread
        sharedHash[threadIdx.x+1] = hash;

        if (index > 0 && threadIdx.x == 0)
        {
            // first thread in block must load neighbor particle hash
            sharedHash[0] = gridParticleHash[index-1];
        }
    }

    __syncthreads();

    if (index < numParticles)
    {
        // If this particle has a different cell index to the previous
        // particle then it must be the first particle in the cell,
        // so store the index of this particle in the cell.
        // As it isn't the first particle, it must also be the cell end of
        // the previous particle's cell

        if (index == 0 || hash != sharedHash[threadIdx.x])
        {
            cellStart[hash] = index;

            if (index > 0)
                cellEnd[sharedHash[threadIdx.x]] = index;
        }

        if (index == numParticles - 1)
        {
            cellEnd[hash] = index + 1;
        }

        // Now use the sorted index to reorder the pos and vel data
        uint sortedIndex = gridParticleIndex[index];
        float4 pos = oldPos[sortedIndex];       // macro does either global read or texture fetch

        sortedPos[index] = pos;
    }


}

/*
 * returns particle-particle interaction
 */
__device__ float4 ppInteraction(float4 x4_pi, float4 x4_pj){
	float3 xr3;
	//TODO assumes cubic box
	float hl = params.boxSize.x/ 2.0f;
	xr3.x = x4_pi.x - x4_pj.x;
	xr3.y = x4_pi.y - x4_pj.y;
	xr3.z = x4_pi.z - x4_pj.z;
	if(xr3.x < - hl) xr3.x += 2*hl;
	if(xr3.x >   hl) xr3.x -= 2*hl;
	if(xr3.y < - hl) xr3.y += 2*hl;
	if(xr3.y >   hl) xr3.y -= 2*hl;
	if(xr3.z < - hl) xr3.z += 2*hl;
	if(xr3.z >   hl) xr3.z -= 2*hl;
	float r2 = dot(xr3,xr3);
	//checks if the particles are the same (distance == 0) or if one particle is dummy (distance == inf)
	if(r2 > params.cutoff*params.cutoff || r2==0.0f ) return make_float4(0.0f); 
	//if(r2==0.0f || isinf(r2)) return make_float4(0.0f); 
	float r6i = 1/(r2*r2*r2);
	float ff = 48*r6i*(r6i-0.5f);
	return make_float4(ff/r2*xr3,ff);
}

/*
 * calculate ppInteraction for a tile in the n x n acceleration matrix
 */
__device__ float4 tile_calculation(float4 myPos, float4 accel){
	extern __shared__ float4 shPos[];
	for( int i = 0; i < blockDim.x; ++i){
		//shPos[i] is accesed by all threads at the same time, but because it is in shared memory, broadcast is used
		accel += ppInteraction(myPos, shPos[i]);
	}
	return accel;
}

/*
 * kernel that calculates acceleration
 * this kernel is executed in parallel so many threads are running this at the same time
 * the thread id that is calculated determines which particle is updated
 */
__global__ void calculate_forces_nbody(float4 *d_x4, float4 *d_a4, float *virial, int n){
	//compute global thread id	
	int gtid = blockIdx.x * blockDim.x + threadIdx.x; 
	//reserve some space in shared memory to store information that must be accessed by all threads at the same time
	extern __shared__ float4 shPos[];
	//reserve space to store own position
	float4 myPos;
	//set acceleration to zero
	float4 acc = make_float4(0.0f);
	//if the thread is responsible for a real (not dummy) particle load my position
	if(gtid < n) myPos = d_x4[gtid];
	//do calculation on a tile (the size of which is determined by the launch configuration)
	for( int tile = 0; tile < gridDim.x ; ++tile){
		//see which particle I am responsible for in this tile
		int idx = tile * blockDim.x + threadIdx.x;
		//if it is a real particle store it's position in shared memory
		//TODO use ()?:
		if(idx < n)	shPos[threadIdx.x] = d_x4[idx];
		//if it is a dummy set the particles position in shared memory to inf
		else shPos[threadIdx.x] = make_float4(logf(0));
		//synchronize to make sure that we're al at the same point of execution, needed for memory broadcast
		__syncthreads();
		//if responsible for a real particle calculate acceleration due to the particles in the tile
		if(gtid < n) acc = tile_calculation(myPos, acc);
		//sync again
		__syncthreads();
	}
	//if real particle store acceleration
	if(gtid < n) {
		d_a4[gtid] = acc;
		virial[gtid] = acc.w;
	}
}

__device__ float4 calculateForcesCell(int3 gridPos, uint index, float4 pos, float4 *sortedPos, uint *cellStart, uint *cellEnd) {
	uint gridHash = calcGridHash(gridPos);

	//get start of bucket for this cell
	uint startIndex = cellStart[gridHash];

	float4 acc = make_float4(0.0f);
	
	if(startIndex != 0xffffffff) { //cell is not empty
		//iterate over particles in this cell
		//get end of bucket for this cell
		uint endIndex = cellEnd[gridHash];
		for( uint j = startIndex; j < endIndex; ++j){
			if( j != index ) { //avoid self
				//printf("particle %d\n", j);
				float4 pos2 = sortedPos[j];
				acc += ppInteraction(pos, pos2);
				//printf("%f %f %f %f\n",acc.x, acc.y, acc.z, acc.w);
			}
		}
	}
	return acc;
}
				

__global__ void calculate_forces_celllist (	float4 *newAcc, float *virial, float4 *sortedPos, 
						uint *gridParticleIndex,
						uint *cellStart, uint *cellEnd,
						uint numParticles) {
	//uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
	uint index = blockIdx.x * blockDim.x + threadIdx.x;

	if(index >= numParticles) return;

	//read particle data from sorted arrays
	float4 pos = sortedPos[index];
	float4 acc = make_float4(0.0f);

	int3 gridPos = calcGridPos(make_float3(pos));
	//printf("gridpos %d %d %d\n", gridPos.x, gridPos.y, gridPos.z);

	//examine neighboring cells
	for(int z = -1; z <= 1; ++z) {
		for(int y = -1; y <= 1; ++y) {
			for(int x = -1; x <= 1; ++x) {
				int3 neighborPos = gridPos + make_int3(x,y,z);
				//printf("neighbor %d %d %d\n", neighborPos.x, neighborPos.y, neighborPos.z);
				acc += calculateForcesCell(neighborPos, index, pos, sortedPos, cellStart, cellEnd);
				//printf("%f %f %f %f\n",acc.x, acc.y, acc.z, acc.w);
			}
		}
	}

	// for big particles do separate routines here

	//write new acceleration back to original unsorted location
	uint originalIndex = gridParticleIndex[index];
	newAcc[originalIndex] = acc;
	virial[originalIndex] = acc.w;
}

/*
 * returns particle-particle potential
 */
__device__ float ppPotential(float4 x4_pi, float4 x4_pj){
	float3 xr3;
	//TODO assumes cubic box
	float hl = params.boxSize.x/ 2.0f;
	xr3.x = x4_pi.x - x4_pj.x;
	xr3.y = x4_pi.y - x4_pj.y;
	xr3.z = x4_pi.z - x4_pj.z;
	if(xr3.x < - hl) xr3.x += 2*hl;
	if(xr3.x >   hl) xr3.x -= 2*hl;
	if(xr3.y < - hl) xr3.y += 2*hl;
	if(xr3.y >   hl) xr3.y -= 2*hl;
	if(xr3.z < - hl) xr3.z += 2*hl;
	if(xr3.z >   hl) xr3.z -= 2*hl;
	float r2 = dot(xr3,xr3);
	//checks if the particles are the same (distance == 0) or if one particle is dummy (distance == inf)
	if(r2 > params.cutoff*params.cutoff || r2==0.0f ) return 0.0f; 
	//if(r2==0.0f || isinf(r2)) return make_float4(0.0f); 
	float r6i = 1/(r2*r2*r2);
	return 4*r6i*(r6i-1.0f)-params.potentialCorrection;
}

__device__ float calculatePotentialCell(int3 gridPos, uint index, float4 pos, float4 *sortedPos, uint *cellStart, uint *cellEnd) {
	uint gridHash = calcGridHash(gridPos);

	//get start of bucket for this cell
	uint startIndex = cellStart[gridHash];

	float potential = 0.0f;
	
	if(startIndex != 0xffffffff) { //cell is not empty
		//iterate over particles in this cell
		//get end of bucket for this cell
		uint endIndex = cellEnd[gridHash];
		for( uint j = startIndex; j < endIndex; ++j){
			if( j != index ) { //avoid self
				//printf("particle %d\n", j);
				float4 pos2 = sortedPos[j];
				potential += ppPotential(pos, pos2);
				//printf("%f %f %f %f\n",acc.x, acc.y, acc.z, acc.w);
			}
		}
	}
	return potential;
}

__global__ void calculate_potential_celllist (	float *pot, float4 *sortedPos, 
						uint *gridParticleIndex,
						uint *cellStart, uint *cellEnd,
						uint numParticles) {
	//uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
	uint index = blockIdx.x * blockDim.x + threadIdx.x;

	if(index >= numParticles) return;

	//read particle data from sorted arrays
	float4 pos = sortedPos[index];
	float potential = 0.0f;

	int3 gridPos = calcGridPos(make_float3(pos));
	//printf("gridpos %d %d %d\n", gridPos.x, gridPos.y, gridPos.z);

	//examine neighboring cells
	for(int z = -1; z <= 1; ++z) {
		for(int y = -1; y <= 1; ++y) {
			for(int x = -1; x <= 1; ++x) {
				int3 neighborPos = gridPos + make_int3(x,y,z);
				//printf("neighbor %d %d %d\n", neighborPos.x, neighborPos.y, neighborPos.z);
				potential += calculatePotentialCell(neighborPos, index, pos, sortedPos, cellStart, cellEnd);
				//printf("%f %f %f %f\n",acc.x, acc.y, acc.z, acc.w);
			}
		}
	}

	// for big particles do separate routines here

	//write new acceleration back to original unsorted location
	uint originalIndex = gridParticleIndex[index];
	pot[originalIndex] = potential;
}

#endif
