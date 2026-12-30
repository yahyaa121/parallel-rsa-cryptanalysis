RSA Fermat Factorization — Single-Graph PNG Set
===============================================

Every PNG contains exactly ONE graph (one plotting axes).
All axes use linear scale. The original benchmark CSV files were read only.

Graph inventory:
01–03: MPI process scaling, one separate graph for W01, W02 and W03.
04: MPI best observed performance across all three workloads.
05–07: CUDA launch-configuration performance, one separate graph per workload.
08: Best MPI vs best CUDA measured search interval across all workloads.
09: Driver wall-time comparison for the selected best configurations.

Inputs:
W01: p=1,000,000,007; q=1,000,000,009; N=1,000,000,016,000,000,063; candidate offset=0
W02: p=1,000,000,007; q=1,010,000,011; N=1,010,000,018,070,000,077; candidate offset=12,437
W03: p=1,000,000,007; q=1,100,000,009; N=1,100,000,016,700,000,063; candidate offset=1,191,151

Selection and timing notes:
- MPI best configuration = lowest mean MPI total search-loop time per workload.
- CUDA best configuration = lowest mean CUDA kernel time per workload.
- CUDA N=1 omitted from launch-layout curves because all layouts become <<<1,1>>>.
- MPI search interval includes the search loop and MPI collectives.
- CUDA search interval is the kernel time only; do not call the ratio an end-to-end speedup.
- Driver wall time includes program/launcher startup and runtime overhead.
- Driver wall times are not a perfectly like-for-like launcher comparison: MPI uses mpirun, CUDA does not.
- Error bars represent sample standard deviation across four measured executions.
- Warm-up rows, if present in raw files, are not used for the four-run summaries.
