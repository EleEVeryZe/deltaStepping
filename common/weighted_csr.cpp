#include "weighted_csr.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace graph_io {
namespace {

constexpr std::array<char, 8> magic{'D', 'S', 'T', 'E', 'P', 'C', 'S', 'R'};
constexpr uint32_t version = 1;
constexpr uint32_t directedFlag = 1;
constexpr size_t headerBytes = magic.size() + 4 * sizeof(uint32_t);

void requireBinaryEncoding() {
    static_assert(sizeof(int) == 4 && INT_MAX == INT32_MAX);
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
    static_assert(sizeof(std::streamsize) >= 8);
    const uint32_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1) {
        throw std::runtime_error("Weighted CSR requires a little-endian host");
    }
}

void readBytes(std::istream& input, void* data, size_t size) {
    if (size != 0 && !input.read(static_cast<char*>(data), size)) {
        throw std::runtime_error("Incomplete weighted CSR file");
    }
}

void writeBytes(std::ostream& output, const void* data, size_t size) {
    if (size != 0 && !output.write(static_cast<const char*>(data), size)) {
        throw std::runtime_error("Could not write weighted CSR file");
    }
}

void validateGraph(const CSRGraph& graph) {
    validateCsrOffsets(graph);
    const size_t edges = graph.numEdges;
    if (graph.columnIndices.size() != edges || graph.weights.size() != edges) {
        throw std::runtime_error("Invalid weighted CSR array lengths");
    }
    for (size_t e = 0; e < edges; ++e) {
        const int destination = graph.columnIndices[e];
        const double weight = graph.weights[e];
        if (destination < 0 || destination >= graph.numNodes ||
            !std::isfinite(weight) || weight < 0) {
            throw std::runtime_error("Invalid destination or weight in weighted CSR");
        }
    }
}

}  // namespace

bool isWeightedCsr(std::istream& input) {
    const auto position = input.tellg();
    std::array<char, magic.size()> signature{};
    const bool matches = input.read(signature.data(), signature.size()) && signature == magic;
    input.clear();
    if (!input.seekg(position)) {
        throw std::runtime_error("Could not rewind graph input");
    }
    return matches;
}

void validateCsrOffsets(const CSRGraph& graph) {
    if (graph.numNodes <= 0 || graph.numNodes >= INT_MAX || graph.numEdges < 0 ||
        graph.rowOffsets.size() != static_cast<size_t>(graph.numNodes) + 1 ||
        graph.rowOffsets.front() != 0 || graph.rowOffsets.back() != graph.numEdges ||
        !std::is_sorted(graph.rowOffsets.begin(), graph.rowOffsets.end())) {
        throw std::runtime_error("Invalid CSR offsets");
    }
}

CSRGraph readWeightedCsr(std::istream& input) {
    requireBinaryEncoding();
    const auto start = input.tellg();
    std::array<char, magic.size()> signature{};
    readBytes(input, signature.data(), signature.size());
    if (signature != magic) {
        throw std::runtime_error("Invalid weighted CSR signature");
    }

    uint32_t header[4];
    readBytes(input, header, sizeof(header));
    const auto [fileVersion, flags, nodes, edges] = header;
    if (fileVersion != version || flags > directedFlag ||
        nodes == 0 || nodes >= INT_MAX || edges > INT_MAX) {
        throw std::runtime_error("Invalid or unsupported weighted CSR header");
    }

    const size_t rowBytes = (static_cast<size_t>(nodes) + 1) * sizeof(int);
    const size_t columnBytes = static_cast<size_t>(edges) * sizeof(int);
    const size_t weightBytes = static_cast<size_t>(edges) * sizeof(double);
    const auto dataStart = input.tellg();
    input.seekg(0, std::ios::end);
    if (!input || input.tellg() - start !=
                      static_cast<std::streamoff>(headerBytes + rowBytes + columnBytes + weightBytes) ||
        !input.seekg(dataStart)) {
        throw std::runtime_error("Weighted CSR file size does not match its header");
    }

    CSRGraph graph;
    graph.numNodes = static_cast<int>(nodes);
    graph.numEdges = static_cast<int>(edges);
    graph.directed = flags == directedFlag;
    graph.rowOffsets.resize(static_cast<size_t>(nodes) + 1);
    graph.columnIndices.resize(edges);
    graph.weights.resize(edges);
    readBytes(input, graph.rowOffsets.data(), rowBytes);
    readBytes(input, graph.columnIndices.data(), columnBytes);
    readBytes(input, graph.weights.data(), weightBytes);
    validateGraph(graph);
    return graph;
}

void writeWeightedCsr(std::ostream& output, const CSRGraph& graph) {
    requireBinaryEncoding();
    validateGraph(graph);
    const uint32_t header[] = {
        version, graph.directed ? directedFlag : 0U,
        static_cast<uint32_t>(graph.numNodes), static_cast<uint32_t>(graph.numEdges)
    };
    writeBytes(output, magic.data(), magic.size());
    writeBytes(output, header, sizeof(header));
    writeBytes(output, graph.rowOffsets.data(), graph.rowOffsets.size() * sizeof(int));
    writeBytes(output, graph.columnIndices.data(), graph.columnIndices.size() * sizeof(int));
    writeBytes(output, graph.weights.data(), graph.weights.size() * sizeof(double));
}

}  // namespace graph_io
