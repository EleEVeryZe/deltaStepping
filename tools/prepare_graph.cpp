#include "../common/weighted_csr.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>

namespace {

using graph_io::CSRGraph;
constexpr uint64_t defaultSeed = 2026;

// SplitMix64 applied to a key built from the original, zero-based vertex IDs.
double syntheticWeight(uint32_t source, uint32_t destination, bool directed, uint64_t seed) {
    if (!directed && source > destination) {
        std::swap(source, destination);
    }
    const uint64_t edge = (uint64_t{source} << 32) | destination;
    uint64_t x = (edge ^ seed) + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<double>(1 + x % 100);
}

CSRGraph importTp2(std::istream& input, bool directed, uint64_t seed) {
    input.seekg(0, std::ios::end);
    const auto fileBytes = input.tellg();
    input.seekg(0);
    uint32_t header[3];
    if (!input.read(reinterpret_cast<char*>(header), sizeof(header))) {
        throw std::runtime_error("Incomplete TP2 graph header");
    }
    const auto [magic, nodes, edges] = header;
    if (magic != 0xDEADBEEFU || nodes == 0 || nodes >= INT_MAX || edges > INT_MAX ||
        fileBytes != static_cast<std::streamoff>(sizeof(header) + 4ULL * (nodes + uint64_t{edges}))) {
        throw std::runtime_error("Invalid TP2 header or file size");
    }

    CSRGraph graph;
    graph.numNodes = static_cast<int>(nodes);
    graph.numEdges = static_cast<int>(edges);
    graph.directed = directed;
    graph.rowOffsets.resize(static_cast<size_t>(nodes) + 1);
    graph.rowOffsets.back() = graph.numEdges;
    graph.columnIndices.resize(edges);
    if (!input.read(reinterpret_cast<char*>(graph.rowOffsets.data()), 4ULL * nodes) ||
        (edges != 0 && !input.read(reinterpret_cast<char*>(graph.columnIndices.data()), 4ULL * edges))) {
        throw std::runtime_error("Incomplete TP2 adjacency arrays");
    }
    graph_io::validateCsrOffsets(graph);

    graph.weights.resize(edges);
    for (int u = 0; u < graph.numNodes; ++u) {
        for (int e = graph.rowOffsets[u]; e < graph.rowOffsets[u + 1]; ++e) {
            const int v = graph.columnIndices[e];
            if (v < 0 || v >= graph.numNodes) {
                throw std::runtime_error("Invalid destination in TP2 graph");
            }
            graph.weights[e] = syntheticWeight(u, v, directed, seed);
        }
    }
    return graph;
}

std::string_view nextField(std::string_view& fields) {
    constexpr std::string_view whitespace = " \t\r\f\v";
    const size_t start = fields.find_first_not_of(whitespace);
    if (start == std::string_view::npos) {
        fields = {};
        return {};
    }
    fields.remove_prefix(start);
    const auto field = fields.substr(0, fields.find_first_of(whitespace));
    fields.remove_prefix(field.size());
    return field;
}

template <typename Number>
bool parseNumber(std::string_view field, Number& value) {
    if (!field.empty() && field.front() == '+') {
        field.remove_prefix(1);
        if (!field.empty() && field.front() == '-') {
            return false;
        }
    }
    if (field.empty()) {
        return false;
    }
    const auto end = field.data() + field.size();
    const auto result = std::from_chars(field.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

bool nextDataLine(std::istream& input, std::string& line) {
    while (std::getline(input, line)) {
        const auto first = line.find_first_not_of(" \t\r\f\v");
        if (first != std::string::npos && line[first] != '%') {
            return true;
        }
    }
    if (input.bad()) {
        throw std::runtime_error("Error reading Matrix Market input");
    }
    return false;
}

struct MatrixHeader {
    int nodes;
    int entries;
    bool symmetric;
    bool integerWeights;
};

MatrixHeader readMatrixHeader(std::istream& input) {
    std::string line;
    std::getline(input, line);
    std::transform(line.begin(), line.end(), line.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    std::string_view fields(line);
    if (nextField(fields) != "%%matrixmarket" || nextField(fields) != "matrix" ||
        nextField(fields) != "coordinate") {
        throw std::runtime_error("Expected a Matrix Market coordinate matrix");
    }
    const auto field = nextField(fields);
    const auto symmetry = nextField(fields);
    if ((field != "integer" && field != "real") ||
        (symmetry != "symmetric" && symmetry != "general") || !nextField(fields).empty()) {
        throw std::runtime_error("Expected integer or real Matrix Market weights and symmetric or general storage");
    }
    const bool symmetric = symmetry == "symmetric";
    const bool integerWeights = field == "integer";

    nextDataLine(input, line);
    fields = line;
    int rows = 0;
    int columns = 0;
    int entries = 0;
    if (!parseNumber(nextField(fields), rows) || !parseNumber(nextField(fields), columns) ||
        !parseNumber(nextField(fields), entries) || !nextField(fields).empty() ||
        rows <= 0 || rows >= INT_MAX || columns != rows || entries < 0) {
        throw std::runtime_error("Invalid Matrix Market graph dimensions");
    }
    return {rows, entries, symmetric, integerWeights};
}

template <typename VisitArc>
void forEachMatrixArc(std::istream& input, const MatrixHeader& header, VisitArc visit) {
    std::string line;
    int entries = 0;
    while (nextDataLine(input, line)) {
        if (entries == header.entries) {
            throw std::runtime_error("More Matrix Market entries than declared");
        }
        ++entries;
        std::string_view fields(line);
        int source = 0;
        int destination = 0;
        if (!parseNumber(nextField(fields), source) || !parseNumber(nextField(fields), destination) ||
            source < 1 || source > header.nodes || destination < 1 || destination > header.nodes ||
            (header.symmetric && destination > source)) {
            throw std::runtime_error("Invalid endpoints in Matrix Market entry " + std::to_string(entries));
        }

        double weight = 0;
        const auto weightField = nextField(fields);
        bool validWeight;
        if (header.integerWeights) {
            uint64_t integer = 0;
            validWeight = parseNumber(weightField, integer) && integer <= (uint64_t{1} << 53);
            weight = static_cast<double>(integer);
        } else {
            validWeight = parseNumber(weightField, weight) && std::isfinite(weight) && weight >= 0;
        }
        if (!validWeight || !nextField(fields).empty()) {
            throw std::runtime_error("Invalid weight or extra fields in Matrix Market entry " + std::to_string(entries));
        }
        visit(source - 1, destination - 1, weight);
        if (header.symmetric && source != destination) {
            visit(destination - 1, source - 1, weight);
        }
    }
    if (entries != header.entries) {
        throw std::runtime_error("Fewer Matrix Market entries than declared");
    }
}

CSRGraph importMatrixMarket(std::istream& input) {
    const auto header = readMatrixHeader(input);
    const auto firstEntry = input.tellg();
    CSRGraph graph;
    graph.numNodes = header.nodes;
    graph.directed = !header.symmetric;
    graph.rowOffsets.assign(static_cast<size_t>(header.nodes) + 1, 0);

    forEachMatrixArc(input, header, [&](int source, int, double) {
        if (graph.numEdges == INT_MAX) {
            throw std::runtime_error("Matrix Market graph exceeds the 32-bit CSR arc limit");
        }
        ++graph.numEdges;
        ++graph.rowOffsets[source + 1];
    });
    std::partial_sum(graph.rowOffsets.begin(), graph.rowOffsets.end(), graph.rowOffsets.begin());
    graph.columnIndices.resize(graph.numEdges);
    graph.weights.resize(graph.numEdges);
    // An empty matrix can end on the dimensions line without a trailing newline.
    if (graph.numEdges == 0) {
        return graph;
    }

    input.clear();
    if (!input.seekg(firstEntry)) {
        throw std::runtime_error("Could not rewind Matrix Market entries");
    }
    auto cursor = graph.rowOffsets;
    forEachMatrixArc(input, header, [&](int source, int destination, double weight) {
        if (cursor[source] == graph.rowOffsets[source + 1]) {
            throw std::runtime_error("Matrix Market row size changed between passes");
        }
        const int e = cursor[source]++;
        graph.columnIndices[e] = destination;
        graph.weights[e] = weight;
    });
    if (!std::equal(cursor.begin(), cursor.end() - 1, graph.rowOffsets.begin() + 1)) {
        throw std::runtime_error("Matrix Market row size changed between passes");
    }
    return graph;
}

void saveGraph(const std::filesystem::path& outputPath, const CSRGraph& graph) {
    std::string tempPath = outputPath.string() + ".tmp.XXXXXX";
    const int fd = mkstemp(tempPath.data());
    if (fd == -1) {
        throw std::system_error(errno, std::generic_category(), "Could not create " + tempPath);
    }
    close(fd);
    try {
        std::ofstream output(tempPath, std::ios::binary);
        graph_io::writeWeightedCsr(output, graph);
        output.close();
        if (!output) {
            throw std::runtime_error("Could not finish writing " + tempPath);
        }
        std::filesystem::rename(tempPath, outputPath);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(tempPath, ignored);
        throw;
    }
}

void printGraph(const CSRGraph& graph) {
    std::cout << "vertices=" << graph.numNodes << " arcs=" << graph.numEdges
              << " direction=" << (graph.directed ? "directed" : "symmetric") << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    const std::string_view command = argc > 1 ? argv[1] : "";
    const bool tp2 = command == "tp2" && (argc == 5 || argc == 6);
    const bool matrix = command == "matrix-market" && argc == 4;
    const bool inspect = command == "inspect" && argc == 3;
    if (!tp2 && !matrix && !inspect) {
        std::cerr << "Usage:\n"
                  << "  prepare-graph tp2 INPUT OUTPUT directed|symmetric [SEED]\n"
                  << "  prepare-graph matrix-market INPUT OUTPUT\n"
                  << "  prepare-graph inspect INPUT.wcsr\n";
        return EXIT_FAILURE;
    }

    try {
        std::ifstream input(argv[2], std::ios::binary);
        if (!input) {
            throw std::runtime_error("Could not open input");
        }
        if (inspect) {
            printGraph(graph_io::readWeightedCsr(input));
            return EXIT_SUCCESS;
        }

        const std::filesystem::path outputPath(argv[3]);
        if (std::filesystem::exists(outputPath) && std::filesystem::equivalent(argv[2], outputPath)) {
            throw std::runtime_error("Input and output refer to the same file");
        }
        uint64_t seed = defaultSeed;
        const std::string_view direction = tp2 ? argv[4] : "";
        if (tp2 && direction != "directed" && direction != "symmetric") {
            throw std::runtime_error("Expected directed or symmetric for TP2");
        }
        if (tp2 && argc == 6 && !parseNumber(std::string_view(argv[5]), seed)) {
            throw std::runtime_error("Expected an unsigned 64-bit seed");
        }
        const CSRGraph graph = tp2 ? importTp2(input, direction == "directed", seed) : importMatrixMarket(input);
        saveGraph(outputPath, graph);
        printGraph(graph);
    } catch (const std::exception& error) {
        std::cerr << "prepare-graph: " << argv[2] << ": " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
