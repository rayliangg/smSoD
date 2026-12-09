#include <random>

#include "ecga.h"
#include "parameter.h"
#include "random.hpp"

using namespace std;

RandomGenerator randomGenerator;

int main(int argc, char* argv[]) 
{    
    Parameter::parseArguments(argc, argv);
    Parameter::update();

    // random seed unless --seed is given
    if (!Parameter::fixed_seed) {
        random_device rd;
        Parameter::seed = static_cast<long>(rd());
    }
    randomGenerator.seed(Parameter::seed);
    
    Ecga ecga;
    ecga.run();
    return 0;
}
