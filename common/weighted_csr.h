#ifndef DELTA_STEPPING_WEIGHTED_CSR_H
#define DELTA_STEPPING_WEIGHTED_CSR_H

#include <iosfwd>
#include <vector>

namespace graph_io {

struct CSRGraph {
    int numNodes = 0;
    int numEdges = 0;
    bool directed = false;
    std::vector<int> rowOffsets;
    std::vector<int> columnIndices;
    std::vector<double> weights;
};

// The format probe restores the stream to its starting position.
bool isWeightedCsr(std::istream& input);
CSRGraph readWeightedCsr(std::istream& input);
void writeWeightedCsr(std::ostream& output, const CSRGraph& graph);
void validateCsrOffsets(const CSRGraph& graph);

}  // namespace graph_io

#endif
