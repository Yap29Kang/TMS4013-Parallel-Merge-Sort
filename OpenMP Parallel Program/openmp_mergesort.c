/*
* File: openmp_mergesort.c
* Group: Group
* Due Date: 21/12/2026
* How to compile:
* ./deploy_mpi openmp_mergesort.c
* How to execute:
* OMP_NUM_THREADS=4 /opt/mpi/openmp_mergesort
* (OMP_NUM_THREADS sets the number of threads; the program then asks for the array size N,
*  the input pattern and the merge mode)
*
*/

/*
 * ============================================================================
 * Project:     Part II - Parallelism (Parallel Merge Sort using OpenMP)
 *
 * Description:
 *   Shared-memory parallel merge sort.
 *   Phase 1 (data decomposition): the array is split into T balanced chunks
 *            (sizes differ by at most 1). Each thread sorts its own chunk.
 *   Phase 2 (binary-tree merge): sorted runs are merged pairwise, log2(T)
 *            levels, using two ping-pong buffers (no memcpy back each level).
 *   Two merge strategies can be selected for comparison:
 *     mode 0 : one thread merges each pair  (last level = 1 thread, Amdahl limit)
 *     mode 1 : every pair is split into segments with CO-RANKING (merge path),
 *              so all T threads stay busy at every level   (default)
 *   The whole sort is executed 5 times. Every run is displayed and a summary
 *   table with the AVERAGE of the 5 runs is printed at the end.
 *   Same dataset (seed 42), same merge sort and same checksum as the
 *   sequential, MPI and CUDA programs.
 *
 * Input:
 *   The number of threads is set in the normal OpenMP way, with the environment variable
 *   OMP_NUM_THREADS (if it is not set, all cores of the machine are used). The program then asks:
 *   Enter number of elements N : 1 .. 1,000,000,000
 *   Enter input pattern        : random | sorted | reverse | equal | dups   (Enter = random)
 *   Enter merge mode           : 0 = one thread per pair merge, 1 = co-rank parallel merge (Enter = 1)
 *   Invalid input is rejected with an error message and asked again (3 tries).
 *
 * Output:
 *   - First 10 elements before and after sorting
 *   - Text files openmp_T<threads>_N<N>_<pattern>_before.txt and openmp_T<threads>_N<N>_<pattern>_after.txt: the whole array
 *     before and after sorting, one value per line (same N and pattern = file is overwritten;
 *     set SAVE_ARRAYS=0 to skip saving)
 *   - Result of each of the 5 runs (load balance, timings, speedup, efficiency)
 *   - Table: all runs + average
 *   - Memory: algorithm estimate (2N ints) and measured peak RSS (Linux)
 *   - Checksum: sum + FNV-1a hash of the sorted array (must be identical in all 5 runs)
 *   - Verification per run (PASS/FAIL): sorted + same sum as input + equals sequential
 *
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <omp.h>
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
 * Every thread calls this on its OWN chunk, using its own slice of tmp as scratch. */
static void mergeSortBuf(int a[], int tmp[], long n) {
    if (n > 1) mergeSortRec(a, tmp, 0, n - 1);
}

/* ---------- co-ranking (merge path): the key to PARALLEL merging ----------
 * Problem: a normal merge is sequential (each output depends on earlier comparisons).
 * Co-ranking removes that dependency: for an output position k it tells, WITHOUT merging,
 * how many of the first k outputs come from A (call it i); the other j = k - i come from B.
 * Example: A = {1,3,5}, B = {2,4,6}, k = 3: the first 3 outputs are 1,2,3 -> i = 2, j = 1.
 * With (i, j) known for the start and the end of a slice, one thread can merge that slice alone.
 * Method: binary search on i in O(log(min(m,n))). A correct i satisfies
 *     A[i-1] <= B[j]   and   B[j-1] < A[i]      (ties are taken from A first -> stable)
 * If A[i-1] > B[j] we took too many from A (search lower); if B[j-1] >= A[i], too few (search higher). */
static long coRank(long k, const int *A, long m, const int *B, long n) {
    long low  = (k > n) ? k - n : 0;
    long high = (k < m) ? k : m;
    while (low <= high) {
        long i = (low + high) / 2;
        long j = k - i;
        if (i > 0 && j < n && A[i - 1] > B[j])       high = i - 1;  /* took too many from A */
        else if (j > 0 && i < m && B[j - 1] >= A[i]) low  = i + 1;  /* took too few from A  */
        else return i;
    }
    return low;
}

/* Merge ONLY the output slice [o0, o1) of merge(A,B) into out[o0..o1).
 *   1) co-rank o0 and o1 to find which part of A and which part of B feed this slice,
 *   2) run an ordinary sequential merge on just those two small ranges.
 * Different slices only READ A and B and WRITE different parts of out, so many threads can run
 * mergeSegment on different slices at the same time without locks. */
static void mergeSegment(const int *A, long m, const int *B, long n,
                         int *out, long o0, long o1) {
    long i  = coRank(o0, A, m, B, n), j  = o0 - i;
    long iE = coRank(o1, A, m, B, n), jE = o1 - iE;
    long k = o0;
    while (i < iE && j < jE) out[k++] = (A[i] <= B[j]) ? A[i++] : B[j++];
    while (i < iE) out[k++] = A[i++];
    while (j < jE) out[k++] = B[j++];
}

/* ---------- binary-tree merge of R sorted runs (PHASE 2) ----------
 * Run r occupies src[bounds[r] .. bounds[r+1]). Each level merges neighbouring pairs of runs,
 * so the number of runs halves until one fully sorted run is left:
 *     T = 4 threads:   [r0] [r1] [r2] [r3]  ->  [r0+r1] [r2+r3]  ->  [r0+r1+r2+r3]    (log2(T) levels)
 * Two buffers are used "ping-pong": a level reads src and writes dst, then the two swap roles,
 * so nothing has to be copied back after each level.
 *   mode 0: one thread merges a whole pair (at the last level only ONE thread works = bottleneck).
 *   mode 1: each pair is cut into S slices using co-ranking, S = T / pairs, so ALL T threads work on
 *           every level (T = 4: level 1 = 2 pairs x 2 slices, level 2 = 1 pair x 4 slices).
 * Returns the buffer (src or dst) that holds the final sorted array. */
static int *treeMerge(int *src, int *dst, long *bounds, int R, int T, int mode) {
    while (R > 1) {
        /* pairs = runs that have a partner; odd = 1 if the last run has no partner and is simply carried over */
        int pairs = R / 2;
        int odd   = R % 2;
        /* S = slices per pair; units = independent pieces of work in this level (S slices for every pair) */
        int S     = (mode == 1) ? ((T / pairs) > 1 ? T / pairs : 1) : 1; /* segments per pair */
        long units = (long)pairs * S + odd;

        /* PARALLEL LOOP: the units are independent. Each one only READS src and WRITES its own range of
         * dst, so there are no data races. schedule(static) gives every thread an equal share of units.
         * The loop ends with an implicit barrier, so this level is completely finished before the next
         * level starts (the next level reads what this one wrote). */
        #pragma omp parallel for schedule(static) num_threads(T)
        for (long u = 0; u < units; u++) {
            if (u < (long)pairs * S) {
                /* unit u -> pair p, slice s. Slice s covers output positions [tot*s/S, tot*(s+1)/S),
                 * so the slices of a pair differ in size by at most 1 element (balanced). */
                long p = u / S, s = u % S;
                long lo = bounds[2 * p], mid = bounds[2 * p + 1], hi = bounds[2 * p + 2];
                long m = mid - lo, n = hi - mid, tot = m + n;
                mergeSegment(src + lo, m, src + mid, n, dst + lo,
                             tot * s / S, tot * (s + 1) / S);
            } else {                                   /* unpaired last run: carry over */
                long lo = bounds[R - 1], hi = bounds[R];
                memcpy(dst + lo, src + lo, (size_t)(hi - lo) * sizeof(int));
            }
        }

        /* boundaries for the next level: new run k starts where old run 2k started */
        for (int k = 0; k <= pairs; k++) bounds[k] = bounds[2 * k];
        if (odd) bounds[pairs + 1] = bounds[R];
        R = pairs + odd;

        int *t = src; src = dst; dst = t;              /* ping-pong */
    }
    return src;
}

/* ---------- input handling with error checking ---------- */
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

/* Optional numeric prompt: Enter (or no more input) = the default value def. */
static int askLongOpt(const char *prompt, long lo, long hi, long def, long *out, const char *name) {
    char line[128];
    for (int attempt = 0; attempt < 3; attempt++) {
        printf("%s", prompt);
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) { *out = def; return 0; }
        line[strcspn(line, "\r\n")] = '\0';
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0') { *out = def; return 0; }
        if (parseLong(p, lo, hi, out, name) == 0) return 0;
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

int main(void) {
    /* ---- Step 1: N, the data pattern and the merge mode are typed by the user; the number of
     * threads comes from the standard OpenMP variable OMP_NUM_THREADS ---- */
    long N, modeL;
    char pattern[16];
    if (askLong("Enter number of elements N [1 - 1000000000]: ", 1, MAX_N, &N, "N") != 0)
        return 1;
    if (askPattern(pattern, sizeof pattern) != 0)
        return 1;
    if (askLongOpt("Enter merge mode [0 = one thread per pair, 1 = co-rank parallel merge] (Enter = 1): ",
                   0, 1, 1, &modeL, "merge mode") != 0)
        return 1;

    /* omp_get_max_threads() returns the OMP_NUM_THREADS value (or all cores if it is not set) */
    int T = omp_get_max_threads(), mode = (int)modeL;
    if (getenv("OMP_NUM_THREADS") == NULL)
        fprintf(stderr, "Note: OMP_NUM_THREADS is not set, using all %d available cores.\n", T);

    if (T > omp_get_num_procs())
        fprintf(stderr, "Warning: %d threads requested but only %d cores are available: threads will be "
                        "oversubscribed and speedup will not improve.\n", T, omp_get_num_procs());
    if (T > N)
        fprintf(stderr, "Warning: more threads (%d) than elements (%ld): some threads will be idle.\n", T, N);

    /* ---- Step 2: memory. array = the data being sorted; tmp = merge buffer. tmp is also used as
     * scratch space by the local sorts, so the whole algorithm needs only 2N ints. ---- */
    int  *array  = malloc((size_t)N * sizeof(int));
    int  *tmp    = malloc((size_t)N * sizeof(int));     /* merge buffer + local-sort scratch */
    long *counts = malloc((size_t)T * sizeof(long));
    long *bounds = malloc((size_t)(T + 2) * sizeof(long));
    double *sortTimes = calloc((size_t)T, sizeof(double));
    if (!array || !tmp || !counts || !bounds || !sortTimes) {
        fprintf(stderr, "Error: out of memory for N = %ld (needs about %.1f MiB).\n",
                N, 2.0 * N * sizeof(int) / 1048576.0);
        return 1;
    }

    banner("OPENMP MERGE SORT: INPUT AND ARRAYS", BANNER_W);
    printf("OpenMP merge sort: N = %ld, threads = %d, pattern = %s, merge = %s, %d runs\n",
           N, T, pattern, mode == 1 ? "co-rank parallel" : "one thread per pair", RUNS);

    /* ---- Step 3: run the whole sort RUNS (= 5) times; per-run results are stored and averaged at the end ---- */
    double tSort[RUNS], tMerge[RUNS], tTot[RUNS], tSeq[RUNS], spd[RUNS], eff[RUNS], imb[RUNS];
    int ok[RUNS], passCount = 0, allSame = 1;
    double peakMiB = 0.0;
    int *ref = NULL;
    unsigned long long sumIn = 0, hash0 = 0, sumOut = 0, hashOut = 0;
    int savedBefore = 0;                              /* 1 if the "before" file was written */

    for (int r = 0; r < RUNS; r++) {
        fillPattern(array, N, pattern);               /* data generation is NOT timed */
        if (r == 0) {
            sumIn = sumOf(array, N);
            printf("Before (first %ld): ", N < SHOW ? N : SHOW);
            for (long i = 0; i < SHOW && i < N; i++) printf("%d ", array[i]);
            printf("\n");
            char progName[32];                          /* file-name prefix includes the thread count, e.g. openmp_T4 */
            snprintf(progName, sizeof progName, "openmp_T%d", T);
            savedBefore = saveArray(progName, "before", array, N, pattern);   /* not timed */
        }

        /* ---------------- timed parallel region ---------------- */
        double t_start = omp_get_wtime();

        /* LOAD BALANCING (data decomposition): the N elements are split into T chunks, one per thread.
         * Every chunk gets N/T elements and the first N%T chunks get one extra, so sizes differ by at
         * most 1. Merge sort's cost depends almost only on the chunk size (not on the values), so equal
         * chunks mean nearly equal work. bounds[t] = index where chunk t starts. */
        long base = N / T, extra = N % T, off = 0;
        for (int t = 0; t < T; t++) {
            counts[t] = base + (t < extra ? 1 : 0);
            bounds[t] = off;
            off += counts[t];
        }
        bounds[T] = N;

        /* PHASE 1 (parallel local sorts): iteration t sorts chunk t, and schedule(static, 1) gives
         * iteration t to thread t, so each thread sorts its own chunk.
         *  - Chunks do not overlap, so threads never touch the same element (no data race, no locks).
         *  - sortTimes[t] is written by one thread only; it is used later for the load-balance report.
         *  - The local sort uses tmp[bounds[t] ..] as scratch space (also a private slice).
         *  - Looping over chunks (instead of omp_get_thread_num) stays correct even if the runtime
         *    gives fewer threads than requested.
         *  - The implicit barrier at the end of the loop guarantees ALL chunks are sorted before Phase 2. */
        #pragma omp parallel for schedule(static, 1) num_threads(T)
        for (int t = 0; t < T; t++) {
            double a0 = omp_get_wtime();
            mergeSortBuf(array + bounds[t], tmp + bounds[t], counts[t]);  /* scratch = slice of tmp */
            sortTimes[t] = omp_get_wtime() - a0;
        }
        double t_sorted = omp_get_wtime();

        /* PHASE 2 (parallel tree merge): see treeMerge() above. Sorted chunks are merged pairwise,
         * level by level, until the whole array is one sorted run. */
        int *result = treeMerge(array, tmp, bounds, T, T, mode);
        double t_end = omp_get_wtime();
        /* ---------------- end of timed region ---------------- */

        double minS = sortTimes[0], maxS = sortTimes[0], sumS = 0.0;
        for (int t = 0; t < T; t++) {
            if (sortTimes[t] < minS) minS = sortTimes[t];
            if (sortTimes[t] > maxS) maxS = sortTimes[t];
            sumS += sortTimes[t];
        }
        tSort[r]  = t_sorted - t_start;
        tMerge[r] = t_end - t_sorted;
        tTot[r]   = t_end - t_start;
        /* load imbalance = slowest thread's sort time / average thread sort time (1.0 = perfectly balanced) */
        imb[r]    = (sumS > 0) ? maxS / (sumS / T) : 1.0;

        if (r == 0) {
            printf("After  (first %ld): ", N < SHOW ? N : SHOW);
            for (long i = 0; i < SHOW && i < N; i++) printf("%d ", result[i]);
            printf("\n");
            struct rusage ru;                          /* algorithm peak, before the reference exists */
            getrusage(RUSAGE_SELF, &ru);
            peakMiB = ru.ru_maxrss / 1024.0;
            char progName[32];
            snprintf(progName, sizeof progName, "openmp_T%d", T);
            int savedAfter = saveArray(progName, "after", result, N, pattern);   /* not timed */
            reportSaved(progName, N, pattern, savedBefore, savedAfter);
            ref = malloc((size_t)N * sizeof(int));
            if (!ref)
                fprintf(stderr, "Warning: not enough memory for the sequential reference; verification will FAIL.\n");
        }

        /* Sequential reference: timing + verification. The buffer that does not hold the
         * result is reused as scratch space. */
        int *scratch = (result == array) ? tmp : array;
        tSeq[r] = 0.0;
        int pass = 0;
        if (ref) {
            fillPattern(ref, N, pattern);
            double s0 = omp_get_wtime();
            mergeSortBuf(ref, scratch, N);
            tSeq[r] = omp_get_wtime() - s0;
            pass = isSorted(result, N) && memcmp(result, ref, (size_t)N * sizeof(int)) == 0;
        }
        /* Verification of this run: sorted, identical to the sequential result (checked above), same sum
         * as the input, and the same hash as in run 1 */
        sumOut  = sumOf(result, N);
        hashOut = hashOf(result, N);
        if (sumOut != sumIn) pass = 0;
        if (r == 0) hash0 = hashOut;
        else if (hashOut != hash0) { allSame = 0; pass = 0; }
        ok[r] = pass;
        passCount += pass;

        /* speedup = sequential time / parallel time; efficiency = speedup / threads (100% = perfect scaling) */
        spd[r] = (tTot[r] > 0.0) ? tSeq[r] / tTot[r] : 0.0;
        eff[r] = spd[r] / T * 100.0;

        if (r == 0) banner("OPENMP MERGE SORT: PER-RUN DETAILS", BANNER_W);
        printf("\n----- Run %d of %d -----\n", r + 1, RUNS);
        printf("Elements per Thread  : min = %ld, max = %ld\n", counts[T - 1], counts[0]);
        printf("Local Sort (min/max) : %.6f s / %.6f s   (imbalance max/avg = %.3f)\n", minS, maxS, imb[r]);
        printf("Local Sort (wall)    : %.6f s\n", tSort[r]);
        printf("Tree Merge Time      : %.6f s\n", tMerge[r]);
        printf("Total Parallel Time  : %.6f s\n", tTot[r]);
        printf("Sequential Time      : %.6f s\n", tSeq[r]);
        printf("Speedup / Efficiency : %.3fx / %.2f%%\n", spd[r], eff[r]);
        printf("Verification         : %s (N = %ld, threads = %d)\n", pass ? "PASS" : "FAIL", N, T);
    }

    /* ---------------- averages ---------------- */
    /* ---- Step 4: average of the 5 runs ---- */
    double aSort = 0, aMerge = 0, aTot = 0, aSeq = 0, aSpd = 0, aEff = 0, aImb = 0;
    for (int r = 0; r < RUNS; r++) {
        aSort += tSort[r]; aMerge += tMerge[r]; aTot += tTot[r]; aSeq += tSeq[r];
        aSpd += spd[r]; aEff += eff[r]; aImb += imb[r];
    }
    aSort /= RUNS; aMerge /= RUNS; aTot /= RUNS; aSeq /= RUNS; aSpd /= RUNS; aEff /= RUNS; aImb /= RUNS;

    banner("OPENMP MERGE SORT: RESULTS", BANNER_W);
    printf("Threads (T)          : %d  (cores online: %d)\n", T, omp_get_num_procs());
    printf("Array Size (N)       : %ld  (pattern = %s)\n", N, pattern);
    printf("Merge strategy       : %s\n", mode == 1 ? "co-rank parallel merge" : "one thread per pair");
    printf("Algorithm Mem (Est.) : %.2f MiB (array + merge/scratch buffer = 2N ints)\n",
           2.0 * N * sizeof(int) / 1048576.0);
    printf("Peak RSS (measured)  : %.2f MiB (before verification array)\n", peakMiB);
    printf("Checksum             : sum=%llu hash=%016llx (%s in all runs)\n",
           sumOut, hashOut, allSame ? "identical" : "NOT identical");

    /* ---- Step 5: summary table: one row per run plus the Average row ---- */
    const int w[10] = {7, 9, 9, 11, 9, 8, 8, 7, 12};
    const int nc = 9;
    char c[9][24];
    char sumTitle[32];
    snprintf(sumTitle, sizeof sumTitle, "SUMMARY OF %d RUNS", RUNS);
    banner(sumTitle, tableWidth(w, nc));
    sep(w, nc);
    snprintf(c[0], 24, "Run");        snprintf(c[1], 24, "Sort (s)");   snprintf(c[2], 24, "Merge (s)");
    snprintf(c[3], 24, "Parallel (s)"); snprintf(c[4], 24, "Seq (s)");  snprintf(c[5], 24, "Speedup");
    snprintf(c[6], 24, "Eff (%%)");   snprintf(c[7], 24, "Imbal.");     snprintf(c[8], 24, "Verification");
    row(w, nc, c);
    sep(w, nc);
    for (int r = 0; r < RUNS; r++) {
        snprintf(c[0], 24, "%d", r + 1);
        snprintf(c[1], 24, "%.6f", tSort[r]);  snprintf(c[2], 24, "%.6f", tMerge[r]);
        snprintf(c[3], 24, "%.6f", tTot[r]);   snprintf(c[4], 24, "%.6f", tSeq[r]);
        snprintf(c[5], 24, "%.3fx", spd[r]);   snprintf(c[6], 24, "%.2f", eff[r]);
        snprintf(c[7], 24, "%.3f", imb[r]);    snprintf(c[8], 24, "%s", ok[r] ? "PASS" : "FAIL");
        row(w, nc, c);
    }
    sep(w, nc);
    snprintf(c[0], 24, "Average");
    snprintf(c[1], 24, "%.6f", aSort);  snprintf(c[2], 24, "%.6f", aMerge);
    snprintf(c[3], 24, "%.6f", aTot);   snprintf(c[4], 24, "%.6f", aSeq);
    snprintf(c[5], 24, "%.3fx", aSpd);  snprintf(c[6], 24, "%.2f", aEff);
    snprintf(c[7], 24, "%.3f", aImb);   snprintf(c[8], 24, "%d/%d PASS", passCount, RUNS);
    row(w, nc, c);
    sep(w, nc);
    bannerEnd(tableWidth(w, nc));

    free(array); free(tmp); free(counts); free(bounds); free(sortTimes); free(ref);
    return (passCount == RUNS) ? 0 : 1;
}