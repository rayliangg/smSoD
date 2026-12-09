#pragma once

#include <vector>

class Point 
{
public:
    int code;                 
    std::vector<double> components;

    //ctor
    Point();                              
    Point(std::vector<double>&& comp);             
};
