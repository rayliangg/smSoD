#pragma once

#include <vector>

// codes: one row of N ints per group
// out[p] = sum of log2(count) over the population for pair (pa[p], pb[p])
// fresh: true when codes is a new table, false when rows were only added
//        at the end since the last call
// stops the program when there is no gpu or a gpu error
void gpuPairCount(const std::vector<int>& codes, int N, bool fresh,
                  const std::vector<int>& pa, const std::vector<int>& pb,
                  std::vector<double>& out);
