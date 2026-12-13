/*
* File: mpi_mergesort.c
* Group: Group
* Due Date: 21/12/2026
* How to compile:
* ./deploy_mpi mpi_mergesort.c
* How to execute:
* mpirun --hostfile ~/mpi_hosts -np 8 --map-by node --bind-to none /opt/mpi/mpi_mergesort
* (-np sets the number of processes; the program then asks for the array size N and the input pattern;
*  on the Pi cluster: mpirun --hostfile hosts -np 8 ./mpi_mergesort)
*
*/

/*
 * ============================================================================
 * Project:     Part II - Parallelism (Parallel Merge Sort using MPI)
 *
 * Description:
 *   Distributed-memory parallel merge sort.
 *   Rank 0 generates N integers (seed 42), distributes balanced chunks with
 *   MPI_Scatterv, every process sorts its chunk, and sorted chunks are merged
 *   back to rank 0 with a binary-tree merge (MPI_Send/MPI_Recv).
 *
 *   NUMBER OF PROCESSES: set in the normal MPI way with mpirun -np <P>.
 *   Every process started by mpirun takes part in the sort.
 *
 *   The sort is executed 5 times. Every run is displayed and a summary table
 *   with the AVERAGE of the 5 runs is printed at the end.
 *   Same dataset, same merge sort and same checksum as the sequential,
 *   OpenMP and CUDA programs.
 *
 * Input:
 *   The number of processes is given to mpirun (-np). Rank 0 then asks:
 *   Enter number of elements N : 1 .. 1,000,000,000
 *   Enter input pattern        : random | sorted | reverse | equal | dups   (Enter = random)
 *   Invalid input is rejected with an error message and asked again (3 tries).
 *   Only rank 0 reads the keyboard; the values are then broadcast to all ranks.
 *
 * Output:
 *   - Which host runs which rank
 *   - First 10 elements before and after sorting
 *   - Text files mpi_P<np>_N<N>_<pattern>_before.txt and mpi_P<np>_N<N>_<pattern>_after.txt: the whole array
 *     before and after sorting, one value per line (same N and pattern = file is overwritten;
 *     set SAVE_ARRAYS=0 to skip saving)
 *   - Result of each of the 5 runs (load balance, timings, speedup, efficiency)
 *   - Table: all runs + average
 *   - Memory: estimates + MEASURED peak RSS (max over ranks and sum, Linux)
 *   - Checksum: sum + FNV-1a hash of the sorted array (must be identical in all 5 runs)
 *   - Verification per run (PASS/FAIL): sorted + same sum as input + equals sequential
 *
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <mpi.h>
#include <sys/resource.h>

#define RUNS 5
#define SHOW 10
#define MAX_N 1000000000L

/* ---------- sequential merge sort with one caller-supplied scratch buffer ---------- */
/* Merge step: combine the two already-sorted pieces a[left..mid] and a[mid+1..right].
 * Repeatedly move the smaller front element into tmp, then copy tmp back into a.
 * "<=" takes the left element first on ties, so equal values keep their order (stable). */
static void mergeStep(int a[], int tmp[], long left, long mid, long right) {
    long i = left, l = left, r = mid + 1;
    while (l <= mid && r <= right) {
        if (a[l] <= a[r]) tmp[i++] = a[l++];
        else              tmp[i++] = a[r++];
    }
    while (l <= mid)   tmp[i++] = a[l++];
    while (r <= right) tmp[i++] = a[r++];
    for (long k = left; k <= right; k++) a[k] = tmp[k];
}

/* Top-down merge sort: split the range in half, sort each half recursively, then merge.
 * Recursion depth is log2(N) and every level does O(N) merging work -> O(N log N) in total. */
static void mergeSortRec(int a[], int tmp[], long left, long right) {
    if (left >= right) return;
    long mid = left + (right - left) / 2;
    mergeSortRec(a, tmp, left, mid);
    mergeSortRec(a, tmp, mid + 1, right);
    mergeStep(a, tmp, left, mid, right);
}

/* Wrapper: the caller supplies ONE scratch buffer tmp of n ints (no malloc inside the recursion).
 * Every MPI process calls this on its own chunk. */
static void mergeSortBuf(int a[], int tmp[], long n) {
    if (n > 1) mergeSortRec(a, tmp, 0, n - 1);
}

/* Stable merge of two sorted arrays A[0..m) and B[0..n) into out (used by the tree merge) */
static void mergeTwoParts(const int *A, long m, const int *B, long n, int *out) {
    long i = 0, j = 0, k = 0;
    while (i < m && j < n) out[k++] = (A[i] <= B[j]) ? A[i++] : B[j++];
    while (i < m) out[k++] = A[i++];
    while (j < n) out[k++] = B[j++];
}

/* ---------- input handling with error checking (used by rank 0 only) ---------- */
static int parseLong(const char *s, long lo, long hi, long *out, const char *name) {
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    while (*end == ' ' || *end == '\t') end++;
    if (end == s || *end != '\0' || errno == ERANGE) {
        fprintf(stderr, "Error: %s must be an integer (got \"%s\").\n", name, s);
        return -1;
    }
    if (v < lo || v > hi) {
        fprintf(stderr, "Error: %s must be between %ld and %ld (got %ld).\n", name, lo, hi, v);
        return -1;
    }
    *out = v;
    return 0;
}

static int askLong(const char *prompt, long lo, long hi, long *out, const char *name) {
    char line[128];
    for (int attempt = 0; attempt < 3; attempt++) {
        printf("%s", prompt);
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) {
            fprintf(stderr, "Error: no input available (end of input reached).\n");
            return -1;
        }
        line[strcspn(line, "\r\n")] = '\0';
        if (parseLong(line, lo, hi, out, name) == 0) return 0;
    }
    fprintf(stderr, "Error: too many invalid attempts.\n");
    return -1;
}

/* ---------- helpers shared by all project programs ---------- */
static int validPattern(const char *p) {
    return !strcmp(p, "random") || !strcmp(p, "sorted") || !strcmp(p, "reverse") ||
           !strcmp(p, "equal")  || !strcmp(p, "dups");
}

/* Optional prompt: which test-data pattern to use. Enter (or no more input) = "random". */
static int askPattern(char *out, size_t cap) {
    char line[128];
    for (int attempt = 0; attempt < 3; attempt++) {
        printf("Enter input pattern [random | sorted | reverse | equal | dups] (Enter = random): ");
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) { snprintf(out, cap, "random"); return 0; }
        line[strcspn(line, "\r\n")] = '\0';
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        size_t len = strlen(p);
        while (len > 0 && (p[len - 1] == ' ' || p[len - 1] == '\t')) p[--len] = '\0';
        if (len == 0) { snprintf(out, cap, "random"); return 0; }
        if (validPattern(p)) { snprintf(out, cap, "%s", p); return 0; }
        fprintf(stderr, "Error: pattern must be random, sorted, reverse, equal or dups (got \"%s\").\n", p);
    }
    fprintf(stderr, "Error: too many invalid attempts.\n");
    return -1;
}

/* Fills a[0..n) with test data. The seed is FIXED (42), so every run gets exactly the
 * same numbers. Patterns: random = rand() % n; sorted = already ascending; reverse = descending;
 * equal = all values the same; dups = many repeated values (only 16 distinct values). */
static void fillPattern(int *a, long n, const char *pat) {
    srand(42);
    for (long i = 0; i < n; i++) {
        if (!strcmp(pat, "sorted"))        a[i] = (int)i;
        else if (!strcmp(pat, "reverse"))  a[i] = (int)(n - 1 - i);
        else if (!strcmp(pat, "equal"))    a[i] = 7;
        else if (!strcmp(pat, "dups"))     a[i] = rand() % 16;
        else                               a[i] = (int)(rand() % n);
    }
}

/* ---------- save the arrays to text files ----------
 * saveArray() writes the whole array to <prog>_N<N>_<pattern>_<before|after>.txt, one value per line,
 * for example seq_N1000_random_before.txt and seq_N1000_random_after.txt.
 * Opening the file with "w" overwrites an existing file: running again with the same N (and pattern)
 * replaces the old files, while a different N (or pattern) creates new files.
 * Saving is done OUTSIDE the timed region, so it does not change any measured time.
 * Set the environment variable SAVE_ARRAYS=0 to skip saving (useful for very large N).
 * saveArray() is silent and returns 1 if the file was written; reportSaved() then prints the file
 * names in one tidy block right under the "Before" and "After" lines. */
static void arrayFileName(char *name, size_t cap, const char *prog, const char *when, long n, const char *pattern) {
    snprintf(name, cap, "%s_N%ld_%s_%s.txt", prog, n, pattern, when);
}

static int saveArray(const char *prog, const char *when, const int *a, long n, const char *pattern) {
    const char *e = getenv("SAVE_ARRAYS");
    if (e != NULL && strcmp(e, "0") == 0) return 0;     /* saving switched off */
    char name[160];
    arrayFileName(name, sizeof name, prog, when, n, pattern);
    FILE *f = fopen(name, "w");                         /* "w" = create, or overwrite if it exists */
    if (!f) {
        fprintf(stderr, "Warning: cannot write %s (%s).\n", name, strerror(errno));
        return 0;
    }
    for (long i = 0; i < n; i++) fprintf(f, "%d\n", a[i]);
    if (fclose(f) != 0) {
        fprintf(stderr, "Warning: error while writing %s.\n", name);
        return 0;
    }
    return 1;
}

/* ---------- section banners (keep the terminal output neat) ----------
 * banner(title, width): a blank line, then the title centred between '=' characters.
 * bannerEnd(width): a closing line of '=' characters. tableWidth(): printed width of a table. */
#define BANNER_W 63
static void banner(const char *title, int width) {
    int len = (int)strlen(title) + 2;                  /* title plus one space on each side */
    int left = (width - len) / 2;      if (left < 3)  left = 3;
    int right = width - len - left;    if (right < 3) right = 3;
    putchar('\n');
    for (int i = 0; i < left; i++) putchar('=');
    printf(" %s ", title);
    for (int i = 0; i < right; i++) putchar('=');
    putchar('\n');
}
static void bannerEnd(int width) {
    for (int i = 0; i < width; i++) putchar('=');
    putchar('\n');
}
static int tableWidth(const int *w, int n) {            /* matches the layout printed by sep()/row() */
    int t = 1;
    for (int i = 0; i < n; i++) t += w[i] + 3;
    return t;
}

/* Prints which files were saved (a section banner follows, so no separator line is printed here). */
static void reportSaved(const char *prog, long n, const char *pattern, int savedBefore, int savedAfter) {
    char nb[160], na[160];
    arrayFileName(nb, sizeof nb, prog, "before", n, pattern);
    arrayFileName(na, sizeof na, prog, "after", n, pattern);
    if (savedBefore || savedAfter) {
        printf("\nSaved arrays (%ld values each):\n", n);
        if (savedBefore) printf("  before -> %s\n", nb);
        if (savedAfter)  printf("  after  -> %s\n", na);
    }
}

/* ---- Verification helpers ----
 * sumOf: the sorted output must contain exactly the same numbers as the input, so its sum
 * must equal the input's sum (catches lost, duplicated or overwritten values). */
static unsigned long long sumOf(const int *a, long n) {
    unsigned long long s = 0;
    for (long i = 0; i < n; i++) s += (unsigned long long)(unsigned int)a[i];
    return s;
}

/* hashOf: FNV-1a hash of the array contents. The same values in the same order always give
 * the same hash, so it acts as a checksum of the final sorted array. */
static unsigned long long hashOf(const int *a, long n) {   /* FNV-1a 64-bit */
    unsigned long long h = 1469598103934665603ULL;
    for (long i = 0; i < n; i++) {
        h ^= (unsigned long long)(unsigned int)a[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* isSorted: returns 1 if a[i] <= a[i+1] for every neighbouring pair, otherwise 0. */
static int isSorted(const int *a, long n) {
    for (long i = 0; i + 1 < n; i++)
        if (a[i] > a[i + 1]) return 0;
    return 1;
}

/* Table helpers: sep() prints a +-----+ border line, row() prints one row of right-aligned cells. */
static void sep(const int *w, int n) {
    putchar('+');
    for (int i = 0; i < n; i++) { for (int j = 0; j < w[i] + 2; j++) putchar('-'); putchar('+'); }
    putchar('\n');
}
static void row(const int *w, int n, char cells[][24]) {
    for (int i = 0; i < n; i++) printf("| %*s ", w[i], cells[i]);
    printf("|\n");
}

int main(int argc, char *argv[]) {
    int wrank, wsize;
    /* SPMD model: EVERY MPI process runs this same program; the rank (0 .. size-1) decides its role.
     * Rank 0 is the "root": it reads the input, owns the full array and collects the final result.
     * Processes have SEPARATE memory, so data only moves through explicit messages. */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &wrank);
    MPI_Comm_size(MPI_COMM_WORLD, &wsize);

    /* ---------- rank 0 reads and validates the input (N), then broadcasts it ---------- */
    long params[2] = {0, 0};                /* N, status (0 = OK) */
    char pattern[16] = "random";
    if (wrank == 0) {
        int bad = 0;
        long N = 0;
        if (askLong("Enter number of elements N [1 - 1000000000]: ", 1, MAX_N, &N, "N") != 0) bad = 1;
        if (!bad && askPattern(pattern, sizeof pattern) != 0) bad = 1;
        if (bad) params[1] = 1;
        params[0] = N;
    }
    /* Every rank needs N, so rank 0 broadcasts it. status != 0 means invalid input: ALL ranks must
     * leave together, otherwise the others would wait forever for rank 0 (deadlock). */
    MPI_Bcast(params, 2, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(pattern, 16, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (params[1] != 0) {                    /* invalid input: every rank leaves cleanly */
        MPI_Finalize();
        return 1;
    }
    const long N = params[0];

    /* The number of processes is the -np value given to mpirun; ALL of them take part.
     * rank = id of this process (0 .. size-1), size = number of processes. */
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank = wrank, size = wsize;

    /* Show which host runs which rank (useful evidence for the cluster report) */
    char host[MPI_MAX_PROCESSOR_NAME];
    int hlen = 0;
    memset(host, 0, sizeof host);
    MPI_Get_processor_name(host, &hlen);
    char *allHosts = NULL;
    if (rank == 0) allHosts = malloc((size_t)size * MPI_MAX_PROCESSOR_NAME);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, allHosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, comm);
    if (rank == 0) {
        banner("MPI MERGE SORT: INPUT AND ARRAYS", BANNER_W);
        printf("MPI merge sort: N = %ld, processes = %d, pattern = %s, %d runs\n",
               N, size, pattern, RUNS);
        for (int p = 0; p < size; p++)
            printf("  rank %d -> %s\n", p, allHosts + (size_t)p * MPI_MAX_PROCESSOR_NAME);
        free(allHosts);
    }

    /* LOAD BALANCING (data decomposition): rank p gets counts[p] elements starting at index displs[p].
     * Chunk sizes are N/P, and the first N%P ranks get one extra, so they differ by at most 1.
     * Merge sort's cost depends almost only on the chunk size, so equal chunks = equal work.
     * counts[] and displs[] are exactly the arrays that MPI_Scatterv needs. */
    int *counts = malloc((size_t)size * sizeof(int));
    int *displs = malloc((size_t)size * sizeof(int));
    long base = N / size, extra = N % size, offset = 0;
    for (int p = 0; p < size; p++) {
        counts[p] = (int)(base + (p < extra ? 1 : 0));
        displs[p] = (int)offset;
        offset += counts[p];
    }

    /* per-run results (valid on rank 0) */
    double tScat[RUNS], tSort[RUNS], tMerge[RUNS], tTot[RUNS], tSeq[RUNS], spd[RUNS], eff[RUNS], imb[RUNS];
    int ok[RUNS], passCount = 0, allSame = 1;
    double maxRss = 0, sumRss = 0;
    int *ref = NULL, *rtmp = NULL;
    unsigned long long sumIn = 0, hash0 = 0, sumOut = 0, hashOut = 0;
    int savedBefore = 0;                              /* 1 if the "before" file was written (rank 0) */

    for (int r = 0; r < RUNS; r++) {
        /* ---- Step 2: the 5 runs. Each run: generate data -> scatter -> local sort -> tree merge -> verify ---- */
        int *array = NULL;
        if (rank == 0) {                     /* full input only on rank 0 */
            array = malloc((size_t)N * sizeof(int));
            if (!array) {
                fprintf(stderr, "Error: rank 0 out of memory for N = %ld.\n", N);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            fillPattern(array, N, pattern);   /* data generation is NOT timed */
            if (r == 0) {
                sumIn = sumOf(array, N);
                printf("Before (first %ld): ", N < SHOW ? N : SHOW);
                for (long i = 0; i < SHOW && i < N; i++) printf("%d ", array[i]);
                printf("\n");
                char progName[32];                      /* file-name prefix includes the process count, e.g. mpi_P4 */
                snprintf(progName, sizeof progName, "mpi_P%d", size);
                savedBefore = saveArray(progName, "before", array, N, pattern);   /* rank 0 only, not timed */
            }
        }

        long localSize = counts[rank];
        int *local = malloc((localSize > 0 ? (size_t)localSize : 1) * sizeof(int));
        if (!local) {
            fprintf(stderr, "Error: rank %d out of memory.\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        /* All ranks wait at a barrier and start the clock together; the clock is stopped after a second
         * barrier, so Total = the time of the slowest rank (the real time to finish the sort). */
        /* ---------------- timed region ---------------- */
        MPI_Barrier(comm);
        double start_time = MPI_Wtime();

        /* STEP 1 - SCATTER: rank 0 sends chunk p (counts[p] ints starting at array + displs[p]) to rank p.
         * It is a collective call: every rank calls it; 'array' is only used on the root (NULL on the
         * others) and each rank receives its chunk into 'local'. After this every process owns a private
         * piece of the data (data decomposition). */
        MPI_Scatterv(array, counts, displs, MPI_INT, local, (int)localSize, MPI_INT, 0, comm);
        double after_scatter = MPI_Wtime();
        if (rank == 0) { free(array); array = NULL; }   /* free input early: lowers rank-0 peak */

        /* STEP 2 - LOCAL SORT: no communication is needed. All P processes sort their own chunks AT THE
         * SAME TIME; this is where the parallel speedup comes from. stmp is the scratch buffer. */
        double sort_start = MPI_Wtime();
        int *stmp = malloc((localSize > 0 ? (size_t)localSize : 1) * sizeof(int));
        if (!stmp) {
            fprintf(stderr, "Error: rank %d out of memory.\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        mergeSortBuf(local, stmp, localSize);
        free(stmp);
        double sort_end = MPI_Wtime();

        /* STEP 3 - TREE MERGE: sorted chunks are merged pairwise; every level halves the number of active
         * ranks.  Example P = 4:  step 1: rank 1 -> 0 and rank 3 -> 2;   step 2: rank 2 -> 0;   rank 0 ends with all N.
         *   rank % (2*step) == 0  -> receiver: gets the partner's data and merges it with its own
         *   otherwise             -> sender: sends its data to rank (rank - step) and is then finished (break)
         * The size is sent first (tag 0) so the receiver can allocate memory, then the data (tag 1).
         * Every Send has a matching Recv, so there is no deadlock.
         * Note: at each level half of the ranks become idle. This communication + idle time is the cost of
         * the merge phase and is the main reason speedup stays below P. */
        double merge_start = MPI_Wtime();
        for (int step = 1; step < size; step *= 2) {
            if (rank % (2 * step) == 0) {
                int partner = rank + step;
                if (partner < size) {
                    int partnerSize = 0;
                    MPI_Recv(&partnerSize, 1, MPI_INT, partner, 0, comm, MPI_STATUS_IGNORE);
                    int *partnerData = malloc((partnerSize > 0 ? (size_t)partnerSize : 1) * sizeof(int));
                    int *merged = malloc(((localSize + partnerSize) > 0 ? (size_t)(localSize + partnerSize) : 1) * sizeof(int));
                    if (!partnerData || !merged) {
                        fprintf(stderr, "Error: rank %d out of memory during merge.\n", rank);
                        MPI_Abort(MPI_COMM_WORLD, 1);
                    }
                    if (partnerSize > 0)
                        MPI_Recv(partnerData, partnerSize, MPI_INT, partner, 1, comm, MPI_STATUS_IGNORE);
                    mergeTwoParts(local, localSize, partnerData, partnerSize, merged);
                    free(local);
                    free(partnerData);
                    local = merged;
                    localSize += partnerSize;
                }
            } else {
                int partner = rank - step;
                int ls = (int)localSize;
                MPI_Send(&ls, 1, MPI_INT, partner, 0, comm);
                if (ls > 0) MPI_Send(local, ls, MPI_INT, partner, 1, comm);
                free(local);
                local = NULL;
                break;
            }
        }
        double merge_end = MPI_Wtime();

        MPI_Barrier(comm);
        double end_time = MPI_Wtime();
        /* ---------------- end of timed region ---------------- */

        /* Load-balance statistics gathered on rank 0 */
        /* Load-balance statistics: combine every rank's local sort time on rank 0 (max, min, sum).
         * Imbalance = max / average; 1.0 means all ranks needed the same time. */
        double my_sort = sort_end - sort_start, maxS = 0, minS = 0, sumS = 0;
        MPI_Reduce(&my_sort, &maxS, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
        MPI_Reduce(&my_sort, &minS, 1, MPI_DOUBLE, MPI_MIN, 0, comm);
        MPI_Reduce(&my_sort, &sumS, 1, MPI_DOUBLE, MPI_SUM, 0, comm);

        if (r == 0) {                        /* measured algorithm peak memory (before reference exists) */
            struct rusage ru;
            getrusage(RUSAGE_SELF, &ru);
            double mine = ru.ru_maxrss / 1024.0;   /* MiB, Linux */
            MPI_Reduce(&mine, &maxRss, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
            MPI_Reduce(&mine, &sumRss, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
        }

        if (rank == 0) {
            if (r == 0) {
                printf("After  (first %ld): ", N < SHOW ? N : SHOW);
                for (long i = 0; i < SHOW && i < N; i++) printf("%d ", local[i]);
                printf("\n");
                char progName[32];
                snprintf(progName, sizeof progName, "mpi_P%d", size);
                int savedAfter = saveArray(progName, "after", local, N, pattern);   /* rank 0 holds the full sorted array; not timed */
                reportSaved(progName, N, pattern, savedBefore, savedAfter);
                ref  = malloc((size_t)N * sizeof(int));
                rtmp = malloc((size_t)N * sizeof(int));
                if (!ref || !rtmp)
                    fprintf(stderr, "Warning: not enough memory for the sequential reference; verification will FAIL.\n");
            }

            tScat[r]  = after_scatter - start_time;
            tSort[r]  = sort_end - sort_start;
            tMerge[r] = merge_end - merge_start;
            tTot[r]   = end_time - start_time;
            imb[r]    = (sumS > 0) ? maxS / (sumS / size) : 1.0;

            /* Only rank 0 holds the complete sorted result, so only rank 0 verifies it: it sorts the same data
             * sequentially (gives the sequential time for the speedup AND the reference result) and compares. */
            int pass = 0;
            tSeq[r] = 0.0;
            if (ref && rtmp) {
                fillPattern(ref, N, pattern);
                double s0 = MPI_Wtime();
                mergeSortBuf(ref, rtmp, N);
                tSeq[r] = MPI_Wtime() - s0;
                pass = isSorted(local, N) && memcmp(local, ref, (size_t)N * sizeof(int)) == 0;
            }
            sumOut  = sumOf(local, N);
            hashOut = hashOf(local, N);
            if (sumOut != sumIn) pass = 0;
            if (r == 0) hash0 = hashOut;
            else if (hashOut != hash0) { allSame = 0; pass = 0; }
            ok[r] = pass;
            passCount += pass;

            /* speedup = sequential time / parallel time (the parallel time includes scatter and merge
             * communication); efficiency = speedup / number of processes (100% = perfect scaling) */
            spd[r] = (tTot[r] > 0.0) ? tSeq[r] / tTot[r] : 0.0;
            eff[r] = spd[r] / size * 100.0;

            if (r == 0) banner("MPI MERGE SORT: PER-RUN DETAILS", BANNER_W);
            printf("\n----- Run %d of %d -----\n", r + 1, RUNS);
            printf("Elements per Rank    : min = %d, max = %d\n", counts[size - 1], counts[0]);
            printf("Scatter Time         : %.6f s\n", tScat[r]);
            printf("Local Sort (min/max) : %.6f s / %.6f s   (imbalance max/avg = %.3f)\n", minS, maxS, imb[r]);
            printf("Local Sort (rank 0)  : %.6f s\n", tSort[r]);
            printf("Tree Merge Time      : %.6f s\n", tMerge[r]);
            printf("Total Parallel Time  : %.6f s\n", tTot[r]);
            printf("Sequential Time      : %.6f s\n", tSeq[r]);
            printf("Speedup / Efficiency : %.3fx / %.2f%% (over %d processes)\n", spd[r], eff[r], size);
            printf("Verification         : %s (N = %ld, processes = %d)\n",
                   pass ? "PASS" : "FAIL", N, size);
            free(local);
        }
    }

    if (rank == 0) {
        /* ---- Step 3: average of the 5 runs, then the summary table (one row per run + Average) ---- */
        double aScat = 0, aSort = 0, aMerge = 0, aTot = 0, aSeq = 0, aSpd = 0, aEff = 0, aImb = 0;
        for (int r = 0; r < RUNS; r++) {
            aScat += tScat[r]; aSort += tSort[r]; aMerge += tMerge[r]; aTot += tTot[r];
            aSeq += tSeq[r]; aSpd += spd[r]; aEff += eff[r]; aImb += imb[r];
        }
        aScat /= RUNS; aSort /= RUNS; aMerge /= RUNS; aTot /= RUNS;
        aSeq /= RUNS; aSpd /= RUNS; aEff /= RUNS; aImb /= RUNS;
        double MiB = 1024.0 * 1024.0;

        banner("MPI MERGE SORT: RESULTS", BANNER_W);
        printf("Processes (P)        : %d (the mpirun -np value)\n", size);
        printf("Array Size (N)       : %ld  (pattern = %s)\n", N, pattern);
        printf("Local Sort Mem (Est.): %.2f MiB per rank (chunk + scratch)\n", 2.0 * counts[0] * sizeof(int) / MiB);
        printf("Rank 0 Peak (Est.)   : %.2f MiB (full array + merge buffer, O(N) for any P)\n", 2.0 * N * sizeof(int) / MiB);
        printf("Peak RSS (measured)  : max rank = %.2f MiB, sum of all ranks = %.2f MiB\n", maxRss, sumRss);
        printf("Checksum             : sum=%llu hash=%016llx (%s in all runs)\n",
               sumOut, hashOut, allSame ? "identical" : "NOT identical");

        const int w[10] = {7, 11, 9, 9, 11, 9, 8, 8, 7, 12};
        const int nc = 10;
        char c[10][24];
        char sumTitle[32];
        snprintf(sumTitle, sizeof sumTitle, "SUMMARY OF %d RUNS", RUNS);
        banner(sumTitle, tableWidth(w, nc));
        sep(w, nc);
        snprintf(c[0], 24, "Run");          snprintf(c[1], 24, "Scatter (s)");  snprintf(c[2], 24, "Sort (s)");
        snprintf(c[3], 24, "Merge (s)");    snprintf(c[4], 24, "Total (s)");     snprintf(c[5], 24, "Seq (s)");
        snprintf(c[6], 24, "Speedup");      snprintf(c[7], 24, "Eff (%%)");      snprintf(c[8], 24, "Imbal.");
        snprintf(c[9], 24, "Verification");
        row(w, nc, c);
        sep(w, nc);
        for (int r = 0; r < RUNS; r++) {
            snprintf(c[0], 24, "%d", r + 1);
            snprintf(c[1], 24, "%.6f", tScat[r]);  snprintf(c[2], 24, "%.6f", tSort[r]);
            snprintf(c[3], 24, "%.6f", tMerge[r]); snprintf(c[4], 24, "%.6f", tTot[r]);
            snprintf(c[5], 24, "%.6f", tSeq[r]);   snprintf(c[6], 24, "%.3fx", spd[r]);
            snprintf(c[7], 24, "%.2f", eff[r]);    snprintf(c[8], 24, "%.3f", imb[r]);
            snprintf(c[9], 24, "%s", ok[r] ? "PASS" : "FAIL");
            row(w, nc, c);
        }
        sep(w, nc);
        snprintf(c[0], 24, "Average");
        snprintf(c[1], 24, "%.6f", aScat);  snprintf(c[2], 24, "%.6f", aSort);
        snprintf(c[3], 24, "%.6f", aMerge); snprintf(c[4], 24, "%.6f", aTot);
        snprintf(c[5], 24, "%.6f", aSeq);   snprintf(c[6], 24, "%.3fx", aSpd);
        snprintf(c[7], 24, "%.2f", aEff);   snprintf(c[8], 24, "%.3f", aImb);
        snprintf(c[9], 24, "%d/%d PASS", passCount, RUNS);
        row(w, nc, c);
        sep(w, nc);
        bannerEnd(tableWidth(w, nc));
        free(ref); free(rtmp);
    }

    free(counts);
    free(displs);
    MPI_Finalize();
    return (rank == 0 && passCount != RUNS) ? 1 : 0;
}