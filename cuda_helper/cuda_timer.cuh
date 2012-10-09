#pragma once
#ifndef CUDA_TIMER_CUH
#define CUDA_TIMER_CUH
#include "cuda_errorcheck.cuh"
#include <iostream>
//introduce cuda timer
class EventTimer {
public:
	EventTimer() : mStopped(true) {
		cudaEventCreate(&mStart);
		cudaEventCreate(&mStop);
	}
	~EventTimer() {
		cudaEventDestroy(mStart);
		cudaEventDestroy(mStop);
	}
	void start(cudaStream_t s = 0) {
		#ifdef CUDA_TIME
		if(!mStopped) {
			std::cerr << "error: EventTimer already running" ;
			exit(EXIT_FAILURE);
		}
		myCudaSafeCall(cudaEventRecord(mStart, s)); mStopped = false; 
		#endif
		return;
	}
	void stop(cudaStream_t s = 0)  {
		#ifdef CUDA_TIME
		if(mStopped) {
			std::cerr << "error: EventTimer already stopped" ;
			exit(EXIT_FAILURE);
		}
		myCudaSafeCall(cudaEventRecord(mStop, s)); mStopped = true;
		#endif
		return;
	}
	float elapsed() {
		#ifdef CUDA_TIME
		if (!mStopped) {
			std::cerr << "error: EventTimer still running" ;
			exit(EXIT_FAILURE);
		}
		myCudaSafeCall(cudaEventSynchronize(mStop));
		float elapsed = 0.0f;
		myCudaSafeCall(cudaEventElapsedTime(&elapsed, mStart, mStop));
		return elapsed;
		#else
		return 0.0f;
		#endif
	}
private:
	bool mStopped;
	cudaEvent_t mStart, mStop;
};
#endif
