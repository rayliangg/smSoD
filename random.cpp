#include <array>
#include <cassert>
#include <cstdint>
#include <random>

#include "random.hpp"

void RandomGenerator::seed(long value)
{
	const auto u = static_cast<std::uint64_t>(static_cast<long long>(value));
	std::array<std::uint32_t, 2> parts{
		static_cast<std::uint32_t>(u),
		static_cast<std::uint32_t>(u >> 32u)};
	std::seed_seq seq(parts.begin(), parts.end());
	engine_.seed(seq);
}

double RandomGenerator::uniform01()
{
	// the distribution gives [0, 1), draw again on 0 so the result is in (0, 1)
	std::uniform_real_distribution<double> dist(0.0, 1.0);
	double u;
	do {
		u = dist(engine_);
	} while (u <= 0.0);
	return u;
}

double RandomGenerator::uniform(double min_value, double max_value)
{
	assert(max_value > min_value);
	return (max_value - min_value) * uniform01() + min_value;
}

int RandomGenerator::uniform(int min_value, int max_value)
{
	assert(max_value > min_value);
	std::uniform_int_distribution<int> dist(min_value, max_value);
	return dist(engine_);
}
