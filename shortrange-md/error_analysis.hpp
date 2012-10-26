/**
	@file error_analysis.hpp
	@brief implements the ErrorAnalysis class
	@see ErrorAnalysis
*/
#pragma once
#ifndef ERROR_ANALYSIS_H
#define ERROR_ANALYSIS_H

#include <boost/accumulators/accumulators.hpp>
#include <boost/accumulators/statistics/stats.hpp>
#include <boost/accumulators/statistics/mean.hpp>
#include <boost/accumulators/statistics/variance.hpp>
#include <vector>

namespace ba = boost::accumulators;

/**
	@class ErrorAnalysis
	@brief class for determining mean and error for a observable.
	Uses batch means to avoid correlation
*/
class ErrorAnalysis {
private:
	bool done; ///< set to true if all samples are added and processed
	int nrSamples; ///< total number of samples
	int nrBins; ///< number of bins to divide the samples over
	int samplesPerBin; ///< number of samples per bin
	int count; ///< counter for number of samples already pushed
	std::vector<double> bins; ///< vector of doubles to store the sum of the bins
	/**
		The boost accumulator set.
		Here is where the magic happens
		@see boost::accumulators::accumulator_set
	*/
	ba::accumulator_set< double, features< tag::mean, tag::variance > > acc;
	void process();
public:
	ErrorAnalysis(int _nrSamples, int _nrBins = 10);
	void push(double value);
	double mean();
	double variance();
	double error();
};
	
#endif
