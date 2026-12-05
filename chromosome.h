#pragma once

#include <vector>

#include "parameter.h"

#define MAX_FITNESS 1e9

using namespace std;

class Chromosome 
{
public:
    double fitness = MAX_FITNESS;
    vector<double> genes;

    Chromosome();
    void random();
    void evaluate();

};

inline bool compareChromosome(const Chromosome& first, const Chromosome& second)
{
    return first.fitness < second.fitness;
}

