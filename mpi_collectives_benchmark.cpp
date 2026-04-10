#include <mpi.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cassert>

static constexpr int    NREPS       = 20;    
static constexpr int    WARMUP      = 5;    
static constexpr double BYTES_TO_MB = 1.0 / (1024.0 * 1024.0);

static const std::vector<int> DATA_SIZES = {
    1024,        
    4096,         
    16384,       
    65536,         
    262144,        
    1048576        
};

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 0) ? 0.5 * (v[n/2-1] + v[n/2]) : v[n/2];
}

void print_row(int rank, const std::string& op, int nprocs, int n,
               double lat_us, double bw_mbs) {
    if (rank == 0) {
        std::cout << op << "," << nprocs << "," << n << ","
                  << (n * sizeof(double)) << ","
                  << std::fixed << std::setprecision(3) << lat_us << ","
                  << std::fixed << std::setprecision(3) << bw_mbs << "\n";
    }
}

void bench_bcast(int rank, int nprocs) {
    for (int n : DATA_SIZES) {
        std::vector<double> buf(n, static_cast<double>(rank + 1));

        // Warm-up
        for (int w = 0; w < WARMUP; ++w)
            MPI_Bcast(buf.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        std::vector<double> times(NREPS);
        for (int r = 0; r < NREPS; ++r) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            MPI_Bcast(buf.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            double t1 = MPI_Wtime();
            times[r] = t1 - t0;
        }

        double lat_us = median(times) * 1e6;
        double bytes  = static_cast<double>(n) * sizeof(double);
        double bw     = (bytes * BYTES_TO_MB) / (median(times));

        print_row(rank, "MPI_Bcast", nprocs, n, lat_us, bw);
    }
}

void bench_scatter(int rank, int nprocs) {
    for (int n : DATA_SIZES) {
        // Ensure n is divisible by nprocs
        int chunk = n / nprocs;
        if (chunk == 0) continue;
        int total = chunk * nprocs;

        std::vector<double> sendbuf, recvbuf(chunk);
        if (rank == 0) {
            sendbuf.resize(total);
            std::iota(sendbuf.begin(), sendbuf.end(), 1.0);
        }

        for (int w = 0; w < WARMUP; ++w)
            MPI_Scatter(sendbuf.data(), chunk, MPI_DOUBLE,
                        recvbuf.data(), chunk, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        std::vector<double> times(NREPS);
        for (int r = 0; r < NREPS; ++r) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            MPI_Scatter(sendbuf.data(), chunk, MPI_DOUBLE,
                        recvbuf.data(), chunk, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            double t1 = MPI_Wtime();
            times[r] = t1 - t0;
        }

        double lat_us = median(times) * 1e6;
        // Data moved from root: total * sizeof(double)
        double bytes  = static_cast<double>(total) * sizeof(double);
        double bw     = (bytes * BYTES_TO_MB) / median(times);

        print_row(rank, "MPI_Scatter", nprocs, total, lat_us, bw);
    }
}

void bench_gather(int rank, int nprocs) {
    for (int n : DATA_SIZES) {
        int chunk = n / nprocs;
        if (chunk == 0) continue;
        int total = chunk * nprocs;

        std::vector<double> sendbuf(chunk, static_cast<double>(rank));
        std::vector<double> recvbuf;
        if (rank == 0) recvbuf.resize(total);

        // Warm-up
        for (int w = 0; w < WARMUP; ++w)
            MPI_Gather(sendbuf.data(), chunk, MPI_DOUBLE,
                       recvbuf.data(), chunk, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        std::vector<double> times(NREPS);
        for (int r = 0; r < NREPS; ++r) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            MPI_Gather(sendbuf.data(), chunk, MPI_DOUBLE,
                       recvbuf.data(), chunk, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            double t1 = MPI_Wtime();
            times[r] = t1 - t0;
        }

        double lat_us = median(times) * 1e6;
        double bytes  = static_cast<double>(total) * sizeof(double);
        double bw     = (bytes * BYTES_TO_MB) / median(times);

        print_row(rank, "MPI_Gather", nprocs, total, lat_us, bw);
    }
}

void bench_reduce(int rank, int nprocs) {
    for (int n : DATA_SIZES) {
        std::vector<double> sendbuf(n, 1.0);
        std::vector<double> recvbuf(n, 0.0);

        // Warm-up
        for (int w = 0; w < WARMUP; ++w)
            MPI_Reduce(sendbuf.data(), recvbuf.data(), n,
                       MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        std::vector<double> times(NREPS);
        for (int r = 0; r < NREPS; ++r) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            MPI_Reduce(sendbuf.data(), recvbuf.data(), n,
                       MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            double t1 = MPI_Wtime();
            times[r] = t1 - t0;
        }

        if (rank == 0) {
            for (int i = 0; i < n; ++i)
                assert(std::abs(recvbuf[i] - static_cast<double>(nprocs)) < 1e-9);
        }

        double lat_us = median(times) * 1e6;
        double bytes  = static_cast<double>(n) * sizeof(double);
        double bw     = (bytes * BYTES_TO_MB) / median(times);

        print_row(rank, "MPI_Reduce", nprocs, n, lat_us, bw);
    }
}

void bench_allreduce(int rank, int nprocs) {
    for (int n : DATA_SIZES) {
        std::vector<double> sendbuf(n, 1.0);
        std::vector<double> recvbuf(n, 0.0);

        for (int w = 0; w < WARMUP; ++w)
            MPI_Allreduce(sendbuf.data(), recvbuf.data(), n,
                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        std::vector<double> times(NREPS);
        for (int r = 0; r < NREPS; ++r) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            MPI_Allreduce(sendbuf.data(), recvbuf.data(), n,
                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            double t1 = MPI_Wtime();
            times[r] = t1 - t0;
        }

        for (int i = 0; i < n; ++i)
            assert(std::abs(recvbuf[i] - static_cast<double>(nprocs)) < 1e-9);

        double lat_us = median(times) * 1e6;
        double bytes  = static_cast<double>(n) * sizeof(double);
        double bw     = (bytes * BYTES_TO_MB) / median(times);

        print_row(rank, "MPI_Allreduce", nprocs, n, lat_us, bw);
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (rank == 0) {
        std::cout << "# MPI Collectives Benchmark\n";
        std::cout << "# Processes: " << nprocs
                  << "  | Repetitions: " << NREPS
                  << "  | Warm-up: " << WARMUP << "\n";
        std::cout << "operation,nprocs,elements,bytes,latency_us,bandwidth_mbs\n";
    }

    bench_bcast    (rank, nprocs);
    bench_scatter  (rank, nprocs);
    bench_gather   (rank, nprocs);
    bench_reduce   (rank, nprocs);
    bench_allreduce(rank, nprocs);

    MPI_Finalize();
    return 0;
}
