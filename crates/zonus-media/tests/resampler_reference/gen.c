/*
    libsamplerate's output on the test signals of `tests/resampler_quality.rs`, for the one-time
    comparison of rubato against libsamplerate (P2 media brief, "the resampler is rubato, after a
    quality check"). libsamplerate is what the C++ app links; this is built against the copy its
    CMake build fetched, so the comparison is with exactly that library (0.2.2).

    Build and run (macOS, from the zonus-media checkout):

        L=<zonus C++ checkout>/build/_deps
        cc -O2 -I$L/libsamplerate-src/include crates/zonus-media/tests/resampler_reference/gen.c \
           $L/libsamplerate-build/src/libsamplerate.a -lm -o /tmp/src-gen
        /tmp/src-gen <out-dir>
        ZONUS_LIBSAMPLERATE_DUMPS=<out-dir> cargo test -p zonus-media --test resampler_quality \
            -- --nocapture

    Each case writes `<case>.f32` (the input, mono, raw little-endian float) and
    `<case>.<mode>.f32` for each converter it runs. The signals are defined here and only read by
    the Rust side, so both resamplers see the same samples.
*/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <samplerate.h>

static const char* outDir;

static double nowMs (void)
{
    struct timespec ts;
    clock_gettime (CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void save (const char* name, const float* data, long n)
{
    char path[4096];
    snprintf (path, sizeof path, "%s/%s.f32", outDir, name);
    FILE* f = fopen (path, "wb");
    if (f == NULL || fwrite (data, sizeof (float), (size_t) n, f) != (size_t) n)
    {
        fprintf (stderr, "cannot write %s\n", path);
        exit (1);
    }
    fclose (f);
}

static const struct { int type; const char* name; } modes[] = {
    { SRC_SINC_FASTEST, "fastest" },
    { SRC_SINC_MEDIUM_QUALITY, "medium" },
    { SRC_SINC_BEST_QUALITY, "best" },
};

/* A whole buffer at once, as the importer, the stream windows and tempo analysis use it. */
static void simple (const char* name, const float* in, long n, double fromRate, double toRate)
{
    save (name, in, n);
    const long cap = (long) ceil (n * toRate / fromRate) + 16;
    float* out = calloc ((size_t) cap, sizeof (float));
    for (size_t m = 0; m < sizeof modes / sizeof modes[0]; ++m)
    {
        SRC_DATA d;
        memset (&d, 0, sizeof d);
        d.data_in = in;
        d.input_frames = n;
        d.data_out = out;
        d.output_frames = cap;
        d.src_ratio = toRate / fromRate;
        d.end_of_input = 1;
        /* The best of five runs, for the cost comparison. */
        double best = 1e30;
        for (int run = 0; run < 5; ++run)
        {
            const double t0 = nowMs();
            if (src_simple (&d, modes[m].type, 1) != 0)
                exit (2);
            const double t = nowMs() - t0;
            best = t < best ? t : best;
        }
        char full[256];
        snprintf (full, sizeof full, "%s.%s", name, modes[m].name);
        save (full, out, d.output_frames_gen);
        printf ("%s: %ld in, %ld out, %.2f ms\n", full, n, d.output_frames_gen, best);
    }
    free (out);
}

/* The bridge: 512-frame blocks, the ratio set before each, as Resampler::process does. */
static double driftRatio (long block)
{
    const double t = (double) block * 512.0 / 48000.0;
    return 1.0 + 1e-4 * sin (2.0 * M_PI * t / 2.0);
}

static void drift (const char* name, const float* in, long n)
{
    save (name, in, n);
    for (size_t m = 0; m < 2; ++m) /* fastest (the bridge's) and medium */
    {
        int err = 0;
        SRC_STATE* s = src_new (modes[m].type, 1, &err);
        float* out = calloc ((size_t) n * 2, sizeof (float));
        long produced = 0;
        long block = 0;
        const double t0 = nowMs();
        for (long pos = 0; pos < n; ++block)
        {
            SRC_DATA d;
            memset (&d, 0, sizeof d);
            d.data_in = in + pos;
            d.input_frames = (n - pos) < 512 ? (n - pos) : 512;
            d.data_out = out + produced;
            d.output_frames = 2048;
            d.src_ratio = driftRatio (block);
            if (src_process (s, &d) != 0)
                exit (3);
            pos += d.input_frames_used;
            produced += d.output_frames_gen;
        }
        const double ms = nowMs() - t0;
        src_delete (s);
        char full[256];
        snprintf (full, sizeof full, "%s.%s", name, modes[m].name);
        save (full, out, produced);
        printf ("%s: %ld in, %ld out, %.2f ms\n", full, n, produced, ms);
        free (out);
    }
}

/* Exponential sweep from f0 to f1 over n samples at rate fs: phase 2 pi f0 T / k (e^(k t / T) - 1). */
static void sweep (float* x, long n, double fs, double f0, double f1)
{
    const double T = n / fs, k = log (f1 / f0);
    for (long i = 0; i < n; ++i)
    {
        const double t = i / fs;
        x[i] = (float) (0.5 * sin (2.0 * M_PI * f0 * T / k * (exp (k * t / T) - 1.0)));
    }
}

int main (int argc, char** argv)
{
    if (argc != 2)
    {
        fprintf (stderr, "usage: %s <out-dir>\n", argv[0]);
        return 1;
    }
    outDir = argv[1];

    float* x = calloc (192000, sizeof (float));

    sweep (x, 44100, 44100.0, 20.0, 22000.0);
    simple ("sweep_up", x, 44100, 44100.0, 48000.0);

    sweep (x, 48000, 48000.0, 20.0, 23900.0);
    simple ("sweep_down", x, 48000, 48000.0, 44100.0);

    memset (x, 0, 8192 * sizeof (float));
    x[4000] = 1.0f;
    simple ("impulse_up", x, 8192, 44100.0, 48000.0);
    simple ("impulse_down", x, 8192, 48000.0, 44100.0);

    for (long i = 0; i < 144000; ++i)
        x[i] = (float) (0.5 * sin (2.0 * M_PI * 1000.0 * i / 48000.0));
    drift ("drift_1k", x, 144000);
    for (long i = 0; i < 144000; ++i)
        x[i] = (float) (0.5 * sin (2.0 * M_PI * 12000.0 * i / 48000.0));
    drift ("drift_12k", x, 144000);

    free (x);
    return 0;
}
