#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include "parameter.h"

long Parameter::seed;               // from --seed, or a random one set in main
bool Parameter::fixed_seed = false;

// ecga parameter
int Parameter::pop_size = 200;             
int Parameter::tour_size = 8;              
double Parameter::cross_prob = 0.975;      
int Parameter::max_gen = 2000;            
int Parameter::len_chromo;                 // set in update()

// msod parameter
vector<vector<int>> Parameter::dim_subproblems;   // set in update()

// discretization parameter
double Parameter::split_rate = 0.5;        
double Parameter::decrease_rate = 0.998;        
double Parameter::min_bound = 1e-5;        
double Parameter::lower = -200;           
double Parameter::upper = 200;            

// problem parameter
std::atomic<int> Parameter::nfe{0};
int Parameter::k = 2;                   
int Parameter::m = 5;

// result output parameter
string Parameter::output_file = "../mk.csv"; 


// a whole number from the command line, exits on text like "abc" or "5x"
static long parseNumber(const string& name, const char* text)
{
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE) {
        std::cerr << name << " needs a whole number, got \"" << text << "\"\n";
        std::exit(1);
    }
    return value;
}

// exits when value is outside [lo, hi]
static int checkRange(const string& name, long value, long lo, long hi)
{
    if (value < lo || value > hi) {
        std::cerr << name << " must be between " << lo << " and " << hi
                  << ", got " << value << "\n";
        std::exit(1);
    }
    return static_cast<int>(value);
}

void Parameter::parseArguments(int argc, char* argv[]) 
{
    for (int i = 1; i < argc; ++i) 
    {
        string arg = argv[i];
        if (arg == "--k" && i + 1 < argc) {
            // region.cpp keeps one bit per dimension in a 128-bit mask
            Parameter::k = checkRange(arg, parseNumber(arg, argv[++i]), 1, 128);
        }
        else if (arg == "--m" && i + 1 < argc) {
            Parameter::m = checkRange(arg, parseNumber(arg, argv[++i]), 1, 1000000);
        }
        else if (arg == "--pop" && i + 1 < argc) {
            // a tournament needs tour_size different individuals
            Parameter::pop_size = checkRange(arg, parseNumber(arg, argv[++i]),
                                             Parameter::tour_size, 100000000);
        }
        else if (arg == "--seed" && i + 1 < argc) {
            Parameter::seed = parseNumber(arg, argv[++i]);
            Parameter::fixed_seed = true;
        }
        else if (arg == "--out" && i + 1 < argc) {
            Parameter::output_file = argv[++i];
        }
        else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n"
                      << "Usage: " << (argc > 0 ? argv[0] : "main")
                      << " [--k <int>] [--m <int>] [--pop <int>] [--seed <int>] [--out <file>]\n";
            std::exit(1);
        }
    }
    if (static_cast<long long>(Parameter::m) * Parameter::k > 100000000) {
        std::cerr << "--m * --k is too large\n";
        std::exit(1);
    }

    // find a wrong --out path now, not after the whole run
    std::FILE* out = std::fopen(Parameter::output_file.c_str(), "a");
    if (out == nullptr) {
        std::cerr << "cannot write " << Parameter::output_file << ": "
                  << std::strerror(errno) << "\n";
        std::exit(1);
    }
    std::fclose(out);
}

void Parameter::update() {
    Parameter::dim_subproblems.clear();
    Parameter::len_chromo = Parameter::k * Parameter::m;
    Parameter::dim_subproblems.resize(Parameter::m);
    for (int i = 0; i < Parameter::m; ++i){   
        int left = i * Parameter::k;
        Parameter::dim_subproblems[i].resize(Parameter::k);
        for (int j = 0; j < Parameter::k; ++j){
            Parameter::dim_subproblems[i][j] = (left + j);
        }
    }
}
