#!/usr/bin/env python3
"""CPU gcc baseline for the mid-scale gpucc benchmark set (same files/flags as scripts/bench.py).
Compiles every TU with `gcc -c` in parallel (-j = nproc), best of N runs, for -O0 and -O2."""
import glob, json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "benchmarks")
J = os.cpu_count()
REPEATS = int(os.environ.get("REPEATS", "3"))

P = {
    "zlib": (sorted(f for f in glob.glob(f"{B}/zlib-1.3.1/*.c") if os.path.basename(f) not in ("example.c", "minigzip.c")),
             [f"-I{B}/zlib-1.3.1", "-DHAVE_UNISTD_H", "-D_LARGEFILE64_SOURCE=1"]),
    "lua": (sorted(f for f in glob.glob(f"{B}/lua-5.4.7/src/*.c") if os.path.basename(f) != "luac.c"),
            [f"-I{B}/lua-5.4.7/src", "-DLUA_USE_POSIX"]),
    "zstd": (sorted(f for f in glob.glob(f"{B}/zstd-1.5.6/lib/**/*.c", recursive=True) if "/legacy/" not in f),
             [f"-I{B}/zstd-1.5.6/lib", f"-I{B}/zstd-1.5.6/lib/common", "-DZSTD_DISABLE_ASM", "-DXXH_NAMESPACE=ZSTD_"]),
    "mbedtls": (sorted(glob.glob(f"{B}/mbedtls-2.28.9/library/*.c")),
                [f"-I{B}/mbedtls-2.28.9/include", f"-I{B}/mbedtls-2.28.9/library", "-D_POSIX_C_SOURCE=200112L"]),
    "sqlite": ([f"{B}/sqlite-amalgamation-3470200/sqlite3.c", f"{B}/sqlite-amalgamation-3470200/shell.c"],
               [f"-I{B}/sqlite-amalgamation-3470200", "-D_GNU_SOURCE", "-DSQLITE_THREADSAFE=1", "-DSQLITE_OMIT_LOAD_EXTENSION"]),
}

def build(files, flags, opt, out):
    def one(i_f):
        i, f = i_f
        r = subprocess.run(["gcc", opt, "-w", "-c", f, "-o", f"{out}/{i}.o"] + flags, capture_output=True, text=True)
        if r.returncode: raise RuntimeError(f"{f}: {r.stderr[-300:]}")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(J) as ex: list(ex.map(one, enumerate(files)))
    return time.perf_counter() - t0

res = {"cpu": subprocess.check_output("lscpu | sed -n 's/Model name: *//p'", shell=True, text=True).strip(),
       "jobs": J, "gcc": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0], "projects": {}}
for k, (files, flags) in P.items():
    loc = sum(sum(1 for _ in open(f, "rb")) for f in files)
    row = {"files": len(files), "loc": loc}
    for opt in ("-O0", "-O2"):
        best = 1e9
        for _ in range(REPEATS):
            d = tempfile.mkdtemp(); best = min(best, build(files, flags, opt, d)); shutil.rmtree(d)
        row[opt] = round(best, 3)
    res["projects"][k] = row
    print(f"{k:8s} files={len(files):4d} loc={loc:7d}  -O0 {row['-O0']:6.2f}s  -O2 {row['-O2']:6.2f}s", flush=True)
os.makedirs(f"{ROOT}/results", exist_ok=True)
json.dump(res, open(f"{ROOT}/results/cpu_baseline.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "projects"}))
