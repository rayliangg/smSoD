#include "chromosome.h"
#include "objfun.h"

Chromosome::Chromosome()
    : genes(Parameter::len_chromo)
{}


void Chromosome::random() {
    for (auto& gene : genes) {
        gene = randomGenerator.uniform(Parameter::lower, Parameter::upper);
    }
}


void Chromosome::evaluate() {
    Parameter::nfe.fetch_add(1, std::memory_order_relaxed);
    this->fitness = objectiveFunction(this->genes);
}
