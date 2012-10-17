/*
 * NVIDIA stuff
 * C wrappers around cuda stuff and kernel functions so they can be called from particleSystem.cpp
 */

//TODO see if neccessary
#include<cstdlib>
#include<cstdio>
#include<string.h>

#include<thrust/device_ptr.h>
#include<thrust/for_each.h>
#include<thrust/iterator/zip_iterator.h>
#include <thrust/iterator/constant_iterator.h>
#include<thrust/sort.h>

#include "particles_kernel_impl.cuh"

#include "../cuda_helper/select_device.h"

extern "C" {
	void cudaInit(int cmdArgDevice) {
		int devID = cmdArgDevice;
		devID = findCudaDevice(devID);
	}

	bool checkDeviceCapabilities(int major, int minor) {
		return checkCudaCapabilities(major, minor);
	}

	void allocateDeviceArray(void **devPtr, size_t size)
	{
		//cutilSafeCall(cudaMalloc(devPtr, size));
		myCudaSafeCall(cudaMalloc(devPtr, size));
	}

	void freeDeviceArray(void *devPtr)
	{
		//cutilSafeCall(cudaFree(devPtr));
		myCudaSafeCall(cudaFree(devPtr));
	}

	void copyArrayToDevice(void* device, const void* host, int offset, int size)
	{
		myCudaSafeCall(cudaMemcpy((char *) device + offset, host, size, cudaMemcpyHostToDevice));
	}

	void copyArrayFromDevice(void* host, const void* device, int size)
	{ 
		//cutilSafeCall(cudaMemcpy(host, device, size, cudaMemcpyDeviceToHost));
		myCudaSafeCall(cudaMemcpy(host, device, size, cudaMemcpyDeviceToHost));
	}

	void deviceSync()
	{
		//cutilSafeCall(cudaDeviceSynchronize());
		myCudaSafeCall(cudaDeviceSynchronize());
	}

	void setParameters(SimParams *hostParams)
	{
		// copy parameters to constant memory
		myCudaSafeCall(cudaMemcpyToSymbol(params, hostParams, sizeof(SimParams)));
	}

	uint iDivUp(uint a, uint b) {
		return (a % b != 0) ? ( a / b + 1 ) : ( a / b );
	}

	void computeGridSize(uint n, uint blockSize, uint &numBlocks, uint &numThreads) {
		numThreads = min(blockSize, n);
		numBlocks = iDivUp(n, numThreads);
	}

	/*
	 * compute the acceleration by using the nbody interaction
	 */
	void accelerateNBody(float *pos, float *acc, float *virial, uint numParticles) {
		//TODO set 256?
		uint numBlocks, numThreads;
		computeGridSize(numParticles, 256, numBlocks, numThreads);
		calculate_forces_nbody <<< numBlocks, numThreads, numThreads*sizeof(float4) >>>((float4 *) pos, (float4 *) acc, virial, numParticles);

		//check if kernel invocation generated an error
		myCudaCheckError();
	}
	
	void potentialCelllists( float *potentialEnergy, float *sortedPos, uint *gridParticleIndex, uint *cellStart, uint *cellEnd, uint numParticles) {
		uint numThreads, numBlocks;
		computeGridSize(numParticles, 256, numBlocks, numThreads);
		calculate_potential_celllist <<< numBlocks, numThreads >>> ( 	potentialEnergy, (float4 *) sortedPos, 
										gridParticleIndex, 
										cellStart, cellEnd, 
										numParticles);
		//check if kernel invocation generated an error
		myCudaCheckError();
	}

	void accelerateCelllists( float *newAcc, float *virial, float *sortedPos, uint *gridParticleIndex, uint *cellStart, uint *cellEnd, uint numParticles) {
		uint numThreads, numBlocks;
		computeGridSize(numParticles, 256, numBlocks, numThreads);
		calculate_forces_celllist <<< numBlocks, numThreads >>> ( 	(float4 *) newAcc, virial, (float4 *) sortedPos, 
										gridParticleIndex, 
										cellStart, cellEnd, 
										numParticles);
		//check if kernel invocation generated an error
		myCudaCheckError();
	}

	/*
	 * the function that is called for the first integration step
	 * first the integrate1 functor is constructed with the right time step and box size
	 * then all particles are updated in parallel by using thrust::for_each,
	 * which calls the functor for every particle
	 */
	//TODO make sure box is defined
	void integrateSystem1(	float *pos, float *vel, float *acc, float deltaTime, float3 boxSize, uint numParticles) {
		//construct the functor
		VelocityVerlet1_functor integrate1_op(deltaTime, boxSize);
		//wrap raw pointer to thrust::device_ptr
		thrust::device_ptr<float4> d_pos4((float4 *) pos);
		thrust::device_ptr<float4> d_vel4((float4 *) vel);
		thrust::device_ptr<float4> d_acc4((float4 *) acc);
		
		thrust::for_each(
			/*combine position, velocity and acceleration together in a tuple
			and make them accesible with zip iterator */
			//define begin of the zip iterator
			thrust::make_zip_iterator(thrust::make_tuple(d_pos4,d_vel4,d_acc4)),
			//define end of the zip iterator
			thrust::make_zip_iterator(thrust::make_tuple(d_pos4+numParticles,d_vel4+numParticles,d_acc4+numParticles)),
			//functor to be executed on the tuple
			integrate1_op
		);
	}

	/*
	 * function to call for the second integration step
	 * for explanation see d_integrate1
	 */
	void integrateSystem2( float *vel, float *acc, float *kin, float deltaTime, uint numParticles) {
		VelocityVerlet2_functor integrate2_op(deltaTime);
		thrust::device_ptr<float4> d_vel4((float4 *) vel);
		thrust::device_ptr<float4> d_acc4((float4 *) acc);
		thrust::device_ptr<float> d_tkin(kin);
		thrust::for_each(
			thrust::make_zip_iterator(thrust::make_tuple(d_vel4, d_acc4, d_tkin)),
			thrust::make_zip_iterator(thrust::make_tuple(d_vel4+numParticles, d_acc4+numParticles, d_tkin+numParticles)),
			integrate2_op
		);
	}


	void calcHash( uint *gridParticleHash, uint *gridParticleIndex, float *pos, int numParticles) {
		uint numThreads, numBlocks;
		//TODO 256?
		computeGridSize(numParticles, 256, numBlocks, numThreads);
		
		//execute kernel
		calcHashD<<< numBlocks , numThreads >>>(gridParticleHash,gridParticleIndex, (float4 *) pos, numParticles);

		//check for errors
		myCudaCheckError();
	}

	
	void reorderDataAndFindCellStart(uint *cellStart, uint *cellEnd,
					float *sortedPos,
					uint *gridParticleHash, uint *gridParticleIndex, 
					float *oldPos, float *oldVel, float *oldAcc,
					 uint numParticles, uint numCells) {
		uint numThreads, numBlocks;
		computeGridSize(numParticles, 256, numBlocks, numThreads);

		// set all cells to empty
		myCudaSafeCall(cudaMemset(cellStart, 0xffffffff, numCells*sizeof(uint)));

		uint smemSize = sizeof(uint)*(numThreads+1);
		reorderDataAndFindCellStartD<<< numBlocks, numThreads, smemSize>>>(
			cellStart, cellEnd,
			(float4 *) sortedPos,
			gridParticleHash, gridParticleIndex,
			(float4 *) oldPos, (float4 *) oldVel, (float4 *) oldAcc,
			 numParticles);
		myCudaCheckError();
	}
	
	void sortParticles(uint *dGridParticleHash, uint *dGridParticleIndex, uint numParticles) {
		thrust::sort_by_key(	thrust::device_ptr<uint>(dGridParticleHash),
					thrust::device_ptr<uint>(dGridParticleHash + numParticles),
					thrust::device_ptr<uint>(dGridParticleIndex));
	}

	//TODO replace with thrustReduce
	float calcVirial(float *vir, uint numParticles) {
		thrust::device_ptr<float> tvir(vir);
		return 0.5f*thrust::reduce(tvir, tvir+numParticles);
	}

	//TODO replace with thrustReduce
	float calcKinEnergy(float *ke, uint numParticles) {
		thrust::device_ptr<float> tke(ke);
		return 0.5f*thrust::reduce(tke, tke+numParticles);
	}

	float thrustReduce(float *array, uint numParticles) {
		thrust::device_ptr<float> thrustArray(array);
		return thrust::reduce(thrustArray,thrustArray + numParticles);
	}

	//TODO scaleMomentum should use scaleArray
	void scaleMomentum(float *vel, float ke, uint numParticles, float temperature) {
		thrust::device_ptr<float4> tvel((float4 *)vel);
		//calculate instanteneous temperature
		float instatemp = ke*2/(3*numParticles);
		//compute scalefactor
		float scalefactor = sqrtf(temperature/instatemp);
		//use thrust transform to multiply every particles velocity with the scalefactor in parallel
		thrust::transform(	
				//begin and end of the array to transform
				tvel, tvel + numParticles,
				/*array to multiply with 
				(the use of constant_iterator avoids wasting space on a array filled with constant value) */
				thrust::make_constant_iterator(make_float4(scalefactor)),
				//the begin of the array in which to store the result (in this case overwrites the old array)
				tvel,
				//the functor to call for the transformation, in this case we want to multiply two float4's
				thrust::multiplies<float4>() );
	}

	void scaleArray(float *array, float scalefactor, uint length) {
		thrust::device_ptr<float> tarray(array);
		//use thrust transform to multiply every particles velocity with the scalefactor in parallel
		thrust::transform(	
				//begin and end of the array to transform
				tarray, tarray + length,
				/*array to multiply with 
				(the use of constant_iterator avoids wasting space on a array filled with constant value) */
				thrust::make_constant_iterator(scalefactor),
				//the begin of the array in which to store the result (in this case overwrites the old array)
				tarray,
				//the functor to call for the transformation, in this case we want to multiply two floats
				thrust::multiplies<float>() );
	}
} // extern "C"
