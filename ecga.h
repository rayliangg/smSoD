#pragma once

#include <cstddef>
#include <vector>

#include "chromosome.h"
#include "codetable.h"
#include "mpm.h"
#include "point.h"

class Ecga {
public:
    std::vector<Chromosome> population;
    std::vector<Chromosome> mating_pool;

    Ecga() noexcept;

    void adjustMinBoundFromTopQuartile() noexcept;
    void run() noexcept;
    void evaluate() noexcept;
    std::size_t tournamentWinner(const std::vector<std::size_t>& order,
                                  std::size_t start,
                                  std::size_t tournament_size) const noexcept;
    void tournamentSelection() noexcept;

    // points[subproblem][individual]
    void preEncode(std::vector<std::vector<Point>>& points) noexcept;
    void encode(std::vector<std::vector<Point>>& points,
                std::vector<CodeTable>& codeTables) noexcept;
    void generatePopulation(const std::vector<Group>& groups,
                            const std::vector<CodeTable>& codeTables,
                            const std::vector<std::vector<Point>>& points) noexcept;

    void writeCSV(const Chromosome& best) const noexcept;

private:
    std::vector<std::vector<Point>> points_;
    std::vector<double> decoded_gene_buffer_;
};