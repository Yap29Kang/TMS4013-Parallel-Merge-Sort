/*
* File: seqmain.c
* Group: Group
* Due Date: 21/12/2026
* How to compile:
* ./deploy_mpi seqmain.c
* How to execute:
* ./seqmain
* (the program then asks for the array size N and the input pattern)
*
*/

/*
 * ============================================================================
 * Project:     Part II - Parallelism (Sequential Merge Sort baseline)
 *
 * Description:
 *   Sequential top-down merge sort used as the BASELINE for every speedup in
 *   the project. It uses the same dataset generator, the same
 *   single-scratch-buffer merge sort and the same checksum as
 *   openmp_mergesort.c, mpi_mergesort.c and CUDA_mergesort.cu.
 *   The sort is executed 5 times; every run is displayed and a summary table
 *   with the AVERAGE of the 5 runs is printed at the end.
 *
 * Input (typed by the user when the program asks):
 *   Enter number of elements N : 1 .. 1,000,000,000
 *   Enter input pattern        : random | sorted | reverse | equal | dups   (Enter = random)
 *   Invalid input is rejected with an error message and asked again (3 tries).
 *   Data is generated with srand(42) and rand() % N (for "random"). The other patterns are test
 *   cases: sorted (best case), reverse (worst case), equal and dups (many repeated values).
 *
 * Output:
 *   - First 10 elements before and after sorting
 *   - Text files seq_N<N>_<pattern>_before.txt and seq_N<N>_<pattern>_after.txt: the whole array
 *     before and after sorting, one value per line (same N and pattern = file is overwritten;
 *     set SAVE_ARRAYS=0 to skip saving)
 *   - Table: time and verification of each run + average
 *   - Memory (estimated and measured peak RSS on Linux)
 *   - Checksum: sum + FNV-1a hash of the sorted array (must be identical in all 5 runs)
 *   - Verification per run (PASS/FAIL): sorted + same sum as input + equals qsort()
 *
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <sys/resource.h>

#define RUNS 5
#define SHOW 10
#define MAX_N 1000000000L

/* ---------- sequential merge sort with ONE caller-supplied scratch buffer ---------- */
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

/* Wrapper: the caller supplies ONE scratch buffer tmp of n ints, so there is no malloc/free
 * inside the recursion. The parallel programs use this same sort on their local chunks. */
static void mergeSortBuf(int a[], int tmp[], long n) {
    if (n > 1) mergeSortRec(a, tmp, 0, n - 1);
}

/* ---------- input handling with error checking ---------- */
/* Parse s as an integer in [lo, hi]. Returns 0 on success, -1 (with message) on error. */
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

/* Prompt until a valid value is typed (3 attempts). Returns 0 on success. */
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
    srand(42);                                   /* fixed seed -> identical data in every program */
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

/* Comparison function for qsort(). qsort is an independent reference used to check our merge sort. */
static int cmpInt(const void *x, const void *y) {
    int a = *(const int *)x, b = *(const int *)y;
    return (a > b) - (a < b);
}

/* Monotonic wall-clock time in seconds (not affected by changes of the system clock). */
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ---------- table printing ---------- */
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
    /* ---- Step 1: read and validate the input: N and the data pattern are typed by the user ---- */
    long N;
    char pattern[16];
    if (askLong("Enter number of elements N [1 - 1000000000]: ", 1, MAX_N, &N, "N") != 0)
        return 1;
    if (askPattern(pattern, sizeof pattern) != 0)
        return 1;

    /* ---- Step 2: memory: work = the array being sorted, tmp = scratch buffer for merging (2N ints in total) ---- */
    int *work = malloc((size_t)N * sizeof(int));
    int *tmp  = malloc((size_t)N * sizeof(int));     /* the single scratch buffer */
    if (!work || !tmp) {
        fprintf(stderr, "Error: out of memory for N = %ld (needs about %.1f MiB).\n",
                N, 2.0 * N * sizeof(int) / 1048576.0);
        free(work); free(tmp);
        return 1;
    }

    banner("SEQUENTIAL MERGE SORT: INPUT AND ARRAYS", BANNER_W);
    printf("Sequential merge sort: N = %ld, pattern = %s, %d runs\n", N, pattern, RUNS);

    /* ---- Step 3: run the sort RUNS (= 5) times and record the time and verification of each run ---- */
    double times[RUNS], peakMiB = 0.0;
    int ok[RUNS], allSame = 1, passCount = 0;
    int *ref = NULL;
    unsigned long long sumIn = 0, hash0 = 0, sumOut = 0, hashOut = 0;
    int savedBefore = 0;                              /* 1 if the "before" file was written */

    for (int r = 0; r < RUNS; r++) {
        /* every run starts from the same unsorted data (regenerated, because the previous run sorted the array) */
        fillPattern(work, N, pattern);                /* data generation is NOT timed */
        if (r == 0) {
            sumIn = sumOf(work, N);
            printf("Before (first %ld): ", N < SHOW ? N : SHOW);
            for (long i = 0; i < SHOW && i < N; i++) printf("%d ", work[i]);
            printf("\n");
            savedBefore = saveArray("seq", "before", work, N, pattern);   /* not timed */
        }

        /* only the sort itself is timed (not data generation, printing or verification) */
        double t0 = now_s();
        mergeSortBuf(work, tmp, N);                   /* ---- timed region ---- */
        times[r] = now_s() - t0;

        if (r == 0) {
            printf("After  (first %ld): ", N < SHOW ? N : SHOW);
            for (long i = 0; i < SHOW && i < N; i++) printf("%d ", work[i]);
            printf("\n");
            struct rusage ru;                          /* peak memory of the algorithm itself */
            getrusage(RUSAGE_SELF, &ru);
            peakMiB = ru.ru_maxrss / 1024.0;           /* Linux reports KiB */
            int savedAfter = saveArray("seq", "after", work, N, pattern);   /* not timed */
            reportSaved("seq", N, pattern, savedBefore, savedAfter);
            ref = malloc((size_t)N * sizeof(int));     /* independent reference (qsort) */
            if (ref) {
                fillPattern(ref, N, pattern);
                qsort(ref, (size_t)N, sizeof(int), cmpInt);
            } else {
                fprintf(stderr, "Warning: not enough memory for the qsort reference; verification will FAIL.\n");
            }
        }

        /* Verification of this run: (1) output is sorted, (2) same sum as the input,
         * (3) identical to the qsort reference, (4) same hash as run 1 */
        sumOut = sumOf(work, N);
        hashOut = hashOf(work, N);
        if (r == 0) hash0 = hashOut;
        else if (hashOut != hash0) allSame = 0;

        ok[r] = ref && isSorted(work, N) && sumOut == sumIn &&
                memcmp(work, ref, (size_t)N * sizeof(int)) == 0 && hashOut == hash0;
        passCount += ok[r];
    }

    /* ---- Step 4: average of the 5 runs ---- */
    double avg = 0.0, best = times[0];
    for (int r = 0; r < RUNS; r++) { avg += times[r]; if (times[r] < best) best = times[r]; }
    avg /= RUNS;

    banner("SEQUENTIAL MERGE SORT: RESULTS", BANNER_W);
    printf("Array Size (N)       : %ld  (pattern = %s)\n", N, pattern);
    printf("Algorithm Mem (Est.) : %.2f MiB (work array + scratch = 2N ints)\n",
           2.0 * N * sizeof(int) / 1048576.0);
    printf("Peak RSS (measured)  : %.2f MiB (before the verification array)\n", peakMiB);
    printf("Checksum             : sum=%llu hash=%016llx (%s in all runs)\n",
           sumOut, hashOut, allSame ? "identical" : "NOT identical");

    /* ---- Step 5: summary table: one row per run plus the Average row ---- */
    const int w[3] = {7, 14, 12};
    char c[3][24];
    char sumTitle[32];
    snprintf(sumTitle, sizeof sumTitle, "SUMMARY OF %d RUNS", RUNS);
    banner(sumTitle, tableWidth(w, 3));
    sep(w, 3);
    snprintf(c[0], 24, "Run");  snprintf(c[1], 24, "Sort Time (s)"); snprintf(c[2], 24, "Verification");
    row(w, 3, c);
    sep(w, 3);
    for (int r = 0; r < RUNS; r++) {
        snprintf(c[0], 24, "%d", r + 1);
        snprintf(c[1], 24, "%.6f", times[r]);
        snprintf(c[2], 24, "%s", ok[r] ? "PASS" : "FAIL");
        row(w, 3, c);
    }
    sep(w, 3);
    snprintf(c[0], 24, "Average");
    snprintf(c[1], 24, "%.6f", avg);
    snprintf(c[2], 24, "%d/%d PASS", passCount, RUNS);
    row(w, 3, c);
    sep(w, 3);
    printf("(Best of %d runs: %.6f s)\n", RUNS, best);
    bannerEnd(tableWidth(w, 3));

    free(work); free(tmp); free(ref);
    return (passCount == RUNS) ? 0 : 1;
}