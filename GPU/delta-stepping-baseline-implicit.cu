// CUDA Delta-stepping with implicit buckets and global vertex scans.

#include "delta-stepping-common.cuh"

namespace {

using namespace delta_stepping;

struct ImplicitInsert {
    __device__ void operator()(Bucket, int) const {}
};

__global__ void relaxLightEdges(DeviceGraph graph, DeviceState state) {
    for (size_t i = threadIndex(); i < static_cast<size_t>(graph.numNodes); i += gridStride()) {
        const int u = static_cast<int>(i);
        Distance du;
        if (!claimExpansion(state, u, du)) {
            continue;
        }
        state.inR[u] = 1;
        atomicExch(&state.control->expanded, 1U);
        relaxEdges<true>(graph, state, u, du, ImplicitInsert{});
    }
}

__global__ void relaxHeavyEdges(DeviceGraph graph, DeviceState state) {
    for (size_t i = threadIndex(); i < static_cast<size_t>(graph.numNodes); i += gridStride()) {
        const int u = static_cast<int>(i);
        if (state.inR[u] == 0) {
            continue;
        }
        state.inR[u] = 0;
        relaxEdges<false>(graph, state, u, state.processedDistance[u], ImplicitInsert{});
    }
}

__global__ void findNextBucket(DeviceGraph graph, DeviceState state) {
    // Distances are stable during this kernel.
    for (size_t i = threadIndex(); i < static_cast<size_t>(graph.numNodes); i += gridStride()) {
        const Distance du = state.distances[i];
        if (du == INF) {
            continue;
        }
        const Bucket bucket = getBucket(du, state.delta);
        if (bucket > state.bucket && bucket != NO_BUCKET) {
            atomicMin(&state.control->nextBucket, bucket);
        }
    }
}

struct ImplicitBuckets {
    ImplicitBuckets(const CSRGraph&, int, Control&) {}

    // An empty expansion round terminates the scan-based light closure.
    bool hasLightWork(const Control&) const { return true; }

    void launchLight(DeviceGraph graph, DeviceState state, const Control&,
                     int numBlocks, int numThreads) const {
        relaxLightEdges<<<numBlocks, numThreads>>>(graph, state);
        CUDA_CHECK(cudaGetLastError());
    }

    void launchHeavy(DeviceGraph graph, DeviceState state, const Control&,
                     int numBlocks, int numThreads) const {
        relaxHeavyEdges<<<numBlocks, numThreads>>>(graph, state);
        CUDA_CHECK(cudaGetLastError());
    }

    void launchFindNext(DeviceGraph graph, DeviceState state, const Control&,
                        int numBlocks, int numThreads) const {
        findNextBucket<<<numBlocks, numThreads>>>(graph, state);
        CUDA_CHECK(cudaGetLastError());
    }
};

}  // namespace

int main(int argc, char** argv) {
    return delta_stepping::baselineMain<ImplicitBuckets>(argc, argv);
}
