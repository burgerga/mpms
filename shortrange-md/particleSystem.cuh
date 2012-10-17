/*
 * Copyright 1993-2012 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

extern "C"
{
    void cudaInit(int cmdArgDevice);
    void checkDeviceCapabilities(int major, int minor);

    void allocateDeviceArray(void **devPtr, int size);
    void freeDeviceArray(void *devPtr);

    void threadSync();

    void copyArrayFromDevice(void *host, const void *device, int size);
    void copyArrayToDevice(void *device, const void *host, int offset, int size);


    void setParameters(SimParams *hostParams);

    void integrateSystem1(float *pos,
                         float *vel,
                         float *acc,
                         float deltaTime,
			float3 boxSize,
                         uint numParticles);

	void accelerateNBody(float *pos, float *acc, float *virial, uint numParticles);
	void accelerateCelllists(float *newAcc, float *virial, float *sortedPos, uint *gridParticleIndex, uint *cellStart, uint *cellEnd, uint numParticles);
	void potentialCelllists(float *potentialEnergy, float *sortedPos, uint *gridParticleIndex, uint *cellStart, uint *cellEnd, uint numParticles);
	

    void integrateSystem2(float *vel,
                         float *acc,
                         float *kin,
                         float deltaTime,
                         uint numParticles);

    void calcHash(uint  *gridParticleHash,
                  uint  *gridParticleIndex,
                  float *pos,
                  int    numParticles);

    void reorderDataAndFindCellStart(uint  *cellStart,
                                     uint  *cellEnd,
                                     float *sortedPos,
                                     uint  *gridParticleHash,
                                     uint  *gridParticleIndex,
                                     float *oldPos,
                                     float *oldVel,
                                     float *oldAcc,
                                     uint   numParticles,
                                     uint   numCells);

    void sortParticles(uint *dGridParticleHash, uint *dGridParticleIndex, uint numParticles);

	float calcVirial(float *vir, uint numParticles);	
	float calcKinEnergy(float *ke, uint numParticles);
	float thrustReduce(float *array, uint numParticles);

	void scaleMomentum(float *vel, float ke, uint numParticles, float temperature);
	void scaleArray(float *array, float scalefactor, uint length);

}
