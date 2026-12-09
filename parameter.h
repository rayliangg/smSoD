#pragma once

#include <atomic>
#include <string>
#include <vector>

using namespace std;

class Parameter 
{
public:
    static long seed;                                  
    static bool fixed_seed;      // true when --seed is given
    
    // ecga parameter
    static int pop_size;
    static int tour_size;
    static double cross_prob;
    static int max_gen;
    static int len_chromo;

    // msod parameter
    static vector<vector<int>> dim_subproblems;

    // discretization parameter
    static double split_rate;
    static double decrease_rate;
    static double min_bound;
    static double lower;
    static double upper;

    // problem parameter
    static std::atomic<int> nfe;   // atomic: counted during parallel fitness evaluation
    static int k;
    static int m;

    // result output parameter
    static string output_file;

    
    // parseArguments reads the command line, then update sets the
    // static members that depend on m and k
    static void parseArguments(int argc, char* argv[]);    
    static void update(); 
};
