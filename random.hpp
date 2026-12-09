#ifndef _random_hpp
#define _random_hpp

#include <random>

class RandomGenerator {
private:
    std::mt19937 engine_;

public:
    void seed(long value);
    std::mt19937& engine() { return engine_; }

    double uniform01();
    double uniform(double min_value, double max_value);
    int uniform(int min_value, int max_value);
};

#endif
