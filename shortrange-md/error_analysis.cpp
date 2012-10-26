#include "error_analysis.hpp"

#include <boost/bind.hpp>
#include <boost/ref.hpp>
#include <algorithm> //for_each
#include <cmath>
#include <iostream>

namespace ba = boost::accumulators;

/**
	Constructor. Sets the correct vector size and initializes counter.
	\param _nrSamples the total number of samples
	\param _nrBins the number of bins to use, a minimum of 10 is recommended
*/
ErrorAnalysis::ErrorAnalysis(int _nrSamples, int _nrBins) : nrSamples(_nrSamples) ,nrBins(_nrBins) {
	if ( nrBins == 1)
		std::cerr << "error: will not work with 1 bin will only return the mean" << sd::endl;
	else if(nrBins < 10) 
		std::cerr << "warning: number of bins might be too low for error estimate" << std::endl;
	if(nrSamples % nrBins != 0) {
		std::cerr << "error: nrSamples not a multiple of number of bins" << std::endl;
		exit(EXIT_FAILURE);
	}
	bins.resize(nrBins);
	samplesPerBin = nrSamples / nrBins;
	done = false;
	count = 0;
}
/**
	Processes the data.
	Checks first if all samples are added. 
	Then divides the total of each bin in ErrorAnalysis::bins by the ErrorAnalysis::samplesPerBin	
	Sets ErrorAnalysis::done to @c true.
*/
void ErrorAnalysis::process() {
	if(count < nrSamples) {
		std::cerr << "not all samples added" << std::endl;
		exit(EXIT_FAILURE);
	}
	std::for_each( bins.begin(), bins.end(), 
		boost::bind<void>( boost::ref(acc), boost::bind<double>(std::divides<double>(), _1, samplesPerBin)));
	done = true;
	return;
}

/**
	Pushes a value to the correct bin
*/
void ErrorAnalysis::push(double value) {
	bins[count / samplesPerBin] += value;
	count++;
}

/**
	Returns the mean. First checks ErrorAnalysis::done if ErrorAnalysis::bins is processed already.
	If not, runs ErrorAnalysis::process() first. 
	@see ErrorAnalysis::process 
	@returns the average of the pushed values
*/
double ErrorAnalysis::mean() {
	if(done == false) process();
	return ba::mean(acc);
}

/**
	Returns the unbiased estimator of the variance.
	First checks ErrorAnalysis::done if ErrorAnalysis::bins is processed already.
	If not, runs ErrorAnalysis::process() first. 
	@see ErrorAnalysis::process()
	@returns the unbiased estimator of the variance of the pushed values
*/
double ErrorAnalysis::variance() {
	if(done == false) process();
	//second sample central moment / variance: Sum[(data-Mean[data])^2]/N
	//return boost::accumulators::variance(acc);
	//unbiased estimator of the variance: Sum[(data-Mean[data])^2]/(N-1)
	return ba::variance(acc)*nrBins/(nrBins-1);
}

/**
	Returns the standard error of the mean using the unbiased estimator of the variance.
	The standard error is given by @f$\sqrt{\sigma/n}@f$.
	First checks ErrorAnalysis::done if ErrorAnalysis::bins is processed already.
	If not, runs ErrorAnalysis::process() first. 
	@see ErrorAnalysis::process()
	@returns the standard error of the mean
	
*/
double ErrorAnalysis::error() {
	if(done == false) process();
	//return standard error of the mean: Sqrt[variance/nrsamples]
	return sqrt(variance()/10);
}

