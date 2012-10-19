#pragma once
#ifndef BOOST_RNG_H
#define BOOST_RNG_H

#include <boost/random.hpp>

class BoostRNG {
private:
	uint seed;
	boost::mt19937 rng;
	boost::normal_distribution<float> dist_normal;
	boost::uniform_real<float> dist_uniform;
	boost::variate_generator<boost::mt19937&, boost::normal_distribution<float> > rand_normal;
	boost::variate_generator<boost::mt19937&, boost::uniform_real<float> > rand_uniform;
public:
	BoostRNG(uint seed);
	float uniform();
	float normal();
	uint getSeed();
};
	
#endif
