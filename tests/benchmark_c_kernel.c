/*
 * Standalone single-thread C99 benchmark for psyche-pop-engine.
 * Measures 1,000, 5,000, and 10,000 NPCs across:
 *   - 60 Hz game frame tick (dt = 1/60 s)
 *   - Full 10 Hz fast tick (dt = 0.1 s, spatial Hawkes + events every call)
 *   - Combined 1 Hz tick (dt = 1.0 s, fast + medium OU/IO-HMM every call)
 * Also reports allocated engine bytes and process RSS RAM.
 */

#include "psyche.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #include <psapi.h>
  static double bench_now_ms(void) {
      static LARGE_INTEGER freq = {0};
      LARGE_INTEGER now;
      if (freq.QuadPart == 0) {
          QueryPerformanceFrequency(&freq);
      }
      QueryPerformanceCounter(&now);
      return ((double)now.QuadPart * 1000.0) / (double)freq.QuadPart;
  }
  static double bench_rss_mb(void) {
      PROCESS_MEMORY_COUNTERS pmc;
      if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
          return (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
      }
      return 0.0;
  }
#else
  #if !defined(_POSIX_C_SOURCE)
    #define _POSIX_C_SOURCE 199309L
  #endif
  #include <sys/resource.h>
  #include <time.h>
  static double bench_now_ms(void) {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
  }
  static double bench_rss_mb(void) {
      struct rusage ru;
      if (getrusage(RUSAGE_SELF, &ru) == 0) {
          return (double)ru.ru_maxrss / 1024.0;
      }
      return 0.0;
  }
#endif

static void run_case(const PsycheParamPack* pack, uint32_t n_npcs) {
    PsycheWorld* w = psyche_world_create(n_npcs, pack, 1337u + n_npcs);
    if (!w) {
        fprintf(stderr, "Failed to create world for %u NPCs\n", n_npcs);
        exit(1);
    }

    uint32_t c0 = (n_npcs * 60u) / 100u;
    uint32_t c1 = (n_npcs * 15u) / 100u;
    uint32_t c2 = (n_npcs * 15u) / 100u;
    uint32_t c3 = n_npcs - c0 - c1 - c2;

    psyche_world_spawn_population(w, c0, PSYCHE_ARCHETYPE_CIVILIAN, 100.0f, 100.0f);
    psyche_world_spawn_population(w, c1, PSYCHE_ARCHETYPE_GUARD, 100.0f, 100.0f);
    psyche_world_spawn_population(w, c2, PSYCHE_ARCHETYPE_MERCHANT, 100.0f, 100.0f);
    psyche_world_spawn_population(w, c3, PSYCHE_ARCHETYPE_OUTLAW, 100.0f, 100.0f);

    PsycheWorldStats before, after;
    psyche_world_get_stats(w, &before);

    /* Warmup */
    psyche_world_inject_event(w, PSYCHE_EVENT_EXPLOSION, 50.0f, 50.0f, 35.0f, 1.5f);
    for (int i = 0; i < 10; ++i) {
        psyche_world_step(w, 0.1f, 14.0f);
    }

    /* 1. 60 Hz game frame tick (dt = 1/60 s, 600 ticks = 10 sim seconds) */
    const int n_60hz = 600;
    const double t0_60 = bench_now_ms();
    for (int i = 0; i < n_60hz; ++i) {
        if (i == 120) {
            psyche_world_inject_event(w, PSYCHE_EVENT_VIOLENCE, 42.0f, 58.0f, 24.0f, 1.2f);
        }
        psyche_world_step(w, 1.0f / 60.0f, 14.0f + (float)i * 0.001f);
    }
    const double ms_60 = (bench_now_ms() - t0_60) / (double)n_60hz;

    /* 2. Full 10 Hz fast tick (dt = 0.1 s, 200 ticks = 20 sim seconds) */
    const int n_10hz = 200;
    const double t0_10 = bench_now_ms();
    for (int i = 0; i < n_10hz; ++i) {
        if (i == 50) {
            psyche_world_inject_event(w, PSYCHE_EVENT_THEFT, 60.0f, 40.0f, 18.0f, 1.0f);
        }
        psyche_world_step(w, 0.1f, 15.0f);
    }
    const double ms_10 = (bench_now_ms() - t0_10) / (double)n_10hz;

    /* 3. Combined 1 Hz tick (dt = 1.0 s, 40 ticks, runs 10 fast + 1 med per call) */
    const int n_1hz = 40;
    const double t0_1 = bench_now_ms();
    for (int i = 0; i < n_1hz; ++i) {
        psyche_world_step(w, 1.0f, 16.0f);
    }
    const double ms_1 = (bench_now_ms() - t0_1) / (double)n_1hz;

    psyche_world_get_stats(w, &after);
    if (before.allocated_bytes != after.allocated_bytes) {
        fprintf(stderr, "ERROR: allocated_bytes changed during step (%zu -> %zu)!\n",
                before.allocated_bytes, after.allocated_bytes);
        exit(2);
    }

    const double npcs_per_sec_10 = (double)n_npcs / (ms_10 * 1e-3);
    const double npcs_per_sec_60 = (double)n_npcs / (ms_60 * 1e-3);
    const double arena_mb = (double)after.allocated_bytes / (1024.0 * 1024.0);

    printf(
        "NPCs=%5u | 60Hz=%.4f ms/tick (%.1fM NPC/s) | 10Hz=%.4f ms/tick (%.1fM NPC/s) | "
        "1Hz_burst=%.4f ms/call | arena=%.2f MB | RSS=%.2f MB | delta_alloc=0 B\n",
        n_npcs,
        ms_60, npcs_per_sec_60 / 1e6,
        ms_10, npcs_per_sec_10 / 1e6,
        ms_1,
        arena_mb,
        bench_rss_mb()
    );

    psyche_world_destroy(w);
}

int main(int argc, char** argv) {
    const char* pack_path = (argc > 1) ? argv[1] : "artifacts/default_human_prior.bin";
    PsycheParamPack* pack = NULL;
    PsycheStatus st = psyche_pack_load_file(pack_path, &pack);
    if (st != PSYCHE_OK) {
        fprintf(stderr, "Failed to load pack '%s': %s\n", pack_path, psyche_status_string(st));
        return 1;
    }

    PsychePackInfo info;
    psyche_pack_get_info(pack, &info);
    printf("Pack: %s v%u.%u | %u bytes | CRC32=0x%08X | rho=%.4f\n",
           info.pack_name, info.version_major, info.version_minor,
           info.total_bytes, info.payload_crc32, info.hawkes_spectral_radius);

    run_case(pack, 1000u);
    run_case(pack, 5000u);
    run_case(pack, 10000u);

    psyche_pack_destroy(pack);
    return 0;
}
