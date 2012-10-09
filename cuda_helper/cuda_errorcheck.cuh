#pragma once
#ifndef CUDA_ERROR_CHECK_CUH
#define CUDA_ERROR_CHECK_CUH

#include <cstdlib> //for EXIT_FAILURE
#include <cstdio>

// Put this in the LDFLAGS in the Makefile to turn on error checking
// -DCUDA_ERROR_CHECK

#define myCudaSafeCall( err ) __myCudaSafeCall( err, __FILE__, __LINE__ )
#define myCudaCheckError()    __myCudaCheckError( __FILE__, __LINE__ )

inline void __myCudaSafeCall( cudaError err, const char *file, const int line ) {
	#ifdef CUDA_ERROR_CHECK
	if ( cudaSuccess != err ) {
		fprintf( stderr, "cudaSafeCall() failed at %s:%i : %s\n", file, line, cudaGetErrorString( err ) );
		exit(EXIT_FAILURE);
	}
	#endif
	return;
}

inline void __myCudaCheckError( const char *file, const int line ) {
	#ifdef CUDA_ERROR_CHECK
	cudaError err = cudaGetLastError();
	if ( cudaSuccess != err ) {
		fprintf( stderr, "cudaCheckError() failed at %s:%i : %s\n",
		file, line, cudaGetErrorString( err ) );
		exit(EXIT_FAILURE);
	}

	// More careful checking. However, this will affect performance.
	// Comment away if needed.
	err = cudaDeviceSynchronize();
	if( cudaSuccess != err ) {
		fprintf( stderr, "cudaCheckError() with sync failed at %s:%i : %s\n", file, line, cudaGetErrorString( err ) );
		exit(EXIT_FAILURE);
	}
	#endif
	return;
}

#endif
