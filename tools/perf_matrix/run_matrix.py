#!/usr/bin/env python3
"""Performance and bit-exactness matrix across libvmx versions.

Each variant is a git ref and a kind:
  cpu            the CPU codec only, measured with tools/perf_matrix/cpu_bench.cpp
  hybrid         the CPU codec, plus tests/vulkan_e2e_bench.cpp from that ref
  hybrid-cpuent  the same e2e bench with --cpu-entropy (the CPU fallback of the GPU entropy path)

The CPU bench also measures the 10-bit formats P216 and PA16 (CPU codec only: the hybrid Vulkan path
has no 16-bit input), reported in their own tables and correctness block.

Every ref gets a detached worktree and a build under --work; both are removed at the end
unless --keep is given. Nothing in the checkout is changed. Passes run the variants in
alternating order so that changes in machine load hit all of them.

  python tools/perf_matrix/run_matrix.py
  python tools/perf_matrix/run_matrix.py --variant stock=a1828cb:cpu --variant fix=origin/my-fix:hybrid

To measure another machine with the same binaries, build here and run there (no git or
compiler needed on the target, only Python and the GPU driver):

  python tools/perf_matrix/run_matrix.py --build-only D:/tmp/vmx-bin
  (copy D:/tmp/vmx-bin to the target)
  python run_matrix.py --from-bin <copied dir>         # on the target; writes <dir>/raw and REPORT.md

Exit code 1 when any bitstream or decoded frame differs from the first variant's, or a run
reports a mismatch.
"""
import argparse
import datetime
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

DEFAULT_VARIANTS = [
    "stock=a1828cb:cpu",
    "cpu-opt=58b1997:cpu",
    "hybrid-v1=1bb39c7:hybrid",
    "hybrid-v2=86d1baf:hybrid",
    "gpu-stack=365984e:hybrid",
    "latest=master:hybrid",
    "latest-cpuent=master:hybrid-cpuent",
]
KINDS = ("cpu", "hybrid", "hybrid-cpuent")
SPREAD_FLAG = 0.10


def run(cmd, cwd=None, log=None, check=True):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if log is not None:
        with open(log, "a", encoding="utf-8") as f:
            f.write("$ " + " ".join(cmd) + "\n" + p.stdout + "\n")
    if check and p.returncode != 0:
        tail = "\n".join(p.stdout.splitlines()[-30:])
        raise SystemExit(f"command failed ({p.returncode}): {' '.join(cmd)}\n{tail}")
    return p


def git(*args, check=True):
    return run(["git", "-C", REPO, *args], check=check).stdout.strip()


def gpu_state():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu", "--format=csv,noheader"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=20).stdout.strip()
        return out.splitlines()[0] if out else "n/a"
    except (OSError, subprocess.SubprocessError):
        return "n/a"


def host_info():
    info = {"Date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "Host": platform.node(),
            "OS": platform.platform(), "CPU": platform.processor() or platform.machine()}
    try:
        info["GPU"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                     timeout=20).stdout.strip().replace("\n", "; ")
    except (OSError, subprocess.SubprocessError):
        pass
    if os.name == "nt":
        try:
            info["CPU"] = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                         timeout=30).stdout.strip() or info["CPU"]
        except (OSError, subprocess.SubprocessError):
            pass
    elif os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            m = re.search(r"^model name\s*:\s*(.+)$", fh.read(), re.M)
        if m:
            info["CPU"] = m.group(1)
    return info


def run_all(variants, exes, a, raw):
    """vmx_vulkan_hybrid_test once per hybrid commit, then the passes. Writes raw/ as it goes."""
    with open(os.path.join(raw, "host.txt"), "w", encoding="utf-8") as f:
        for k, v in host_info().items():
            f.write(f"{k}: {v}\n")
        f.write(f"Settings: {a.threads} threads, {a.iters} iterations, {a.passes} passes, res {a.res}\n")
    load_log, results, failures = [], {}, []
    tested = set()
    for v in variants:
        if "test" in exes[v["sha"]] and v["sha"] not in tested:
            tested.add(v["sha"])
            print(f"test {v['name']} ({v['sha'][:10]})", flush=True)
            r = run([exes[v["sha"]]["test"]], check=False)
            with open(os.path.join(raw, f"p1-{v['name']}-test.txt"), "w", encoding="utf-8") as f:
                f.write(r.stdout)
            if r.returncode != 0:
                failures.append(f"{v['name']} vmx_vulkan_hybrid_test: exit {r.returncode}")
            results.setdefault((v["name"], "test"), []).append(r.stdout)

    common = ["--iters", str(a.iters), "--threads", str(a.threads), "--res", a.res]
    for p in range(a.passes):
        order = variants if p % 2 == 0 else list(reversed(variants))
        done_cpu = set()
        for v in order:
            jobs = []
            if v["sha"] not in done_cpu:
                jobs.append(("cpu", [exes[v["sha"]]["cpu"], *common]))
                done_cpu.add(v["sha"])
            if v["kind"] == "hybrid":
                jobs.append(("e2e", [exes[v["sha"]]["e2e"], *common]))
            elif v["kind"] == "hybrid-cpuent":
                jobs.append(("e2e", [exes[v["sha"]]["e2e"], *common, "--cpu-entropy"]))
            for bench, cmd in jobs:
                state = gpu_state()
                t0 = datetime.datetime.now()
                print(f"pass {p + 1} {v['name']} {bench}: GPU {state}", flush=True)
                r = run(cmd, check=False)
                secs = (datetime.datetime.now() - t0).total_seconds()
                name = f"p{p + 1}-{v['name']}-{bench}.txt"
                with open(os.path.join(raw, name), "w", encoding="utf-8") as f:
                    f.write(r.stdout)
                load_log.append((p + 1, v["name"], bench, state, t0.strftime("%H:%M:%S"), secs, r.returncode))
                with open(os.path.join(raw, "runs.tsv"), "a", encoding="utf-8") as f:
                    f.write("\t".join(str(x) for x in load_log[-1]) + "\n")
                if r.returncode != 0:
                    failures.append(f"{name}: exit {r.returncode}")
                results.setdefault((v["name"], bench), []).append(r.stdout)
    return results, load_log, failures


def load_raw(raw):
    results = {}
    for f in sorted(os.listdir(raw)):
        m = re.fullmatch(r"p(\d+)-(.+)-(cpu|e2e|test)\.txt", f)
        if m:
            with open(os.path.join(raw, f), encoding="utf-8") as fh:
                results.setdefault((m.group(2), m.group(3)), []).append(fh.read())
    load_log = []
    tsv = os.path.join(raw, "runs.tsv")
    if os.path.exists(tsv):
        with open(tsv, encoding="utf-8") as fh:
            for line in fh:
                p, n, b, s, t, secs, rc = line.rstrip("\n").split("\t")
                load_log.append((int(p), n, b, s, t, float(secs), int(rc)))
    return results, load_log


def parse_variant(spec):
    m = re.fullmatch(r"([\w.-]+)=([^:]+):([\w-]+)", spec)
    if not m or m.group(3) not in KINDS:
        raise SystemExit(f"bad --variant '{spec}': want NAME=REF:{'|'.join(KINDS)}")
    return {"name": m.group(1), "ref": m.group(2), "kind": m.group(3)}


def tables(text):
    """Markdown tables by heading: {heading prefix: {(size, content, fmt): [cells after fmt]}}."""
    out, heading = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            out[heading] = {}
        elif heading and re.match(r"^\| (1080p|4K) \|", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out[heading][tuple(cells[:3])] = cells[3:]
    return out


def table(parsed, prefix):
    for k, v in parsed.items():
        if k.startswith(prefix):
            return v
    return {}


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def build(ref, sha, kinds, work, log):
    wt = os.path.join(work, sha[:10])
    if not os.path.isdir(wt):
        git("worktree", "add", "--detach", wt, sha)
    gen = ["-G", "Visual Studio 17 2022", "-A", "x64"] if os.name == "nt" else ["-DCMAKE_BUILD_TYPE=Release"]
    cfg = ["--config", "Release"]
    exe = {}
    cb = os.path.join(work, sha[:10] + "-cpu")
    run(["cmake", "-S", HERE, "-B", cb, *gen, f"-DVMX_SRC={os.path.join(wt, 'src')}"], log=log)
    run(["cmake", "--build", cb, *cfg, "--parallel"], log=log)
    exe["cpu"] = find_exe(cb, "vmx_perf_cpu_bench")
    if any(k != "cpu" for k in kinds):
        hb = os.path.join(work, sha[:10] + "-vk")
        run(["cmake", "-S", os.path.join(wt, "tests"), "-B", hb, *gen, "-DVMX_BUILD_VULKAN=ON"], log=log)
        run(["cmake", "--build", hb, *cfg, "--parallel", "--target", "vmx_vulkan_e2e_bench", "vmx_vulkan_hybrid_test"], log=log)
        exe["e2e"] = find_exe(hb, "vmx_vulkan_e2e_bench")
        exe["test"] = find_exe(hb, "vmx_vulkan_hybrid_test")
    return exe


def find_exe(root, name):
    for d, _, files in os.walk(root):
        for f in files:
            if f in (name, name + ".exe"):
                return os.path.join(d, f)
    raise SystemExit(f"{name} not found under {root}")


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", action="append", help="NAME=REF:KIND, repeatable (default: the built-in list)")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--res", default="all", choices=["1080", "4k", "all"])
    ap.add_argument("--work", help="worktrees and builds (default: a new temp dir)")
    ap.add_argument("--out", help="report directory (default: tools/perf_matrix/results/<date>)")
    ap.add_argument("--keep", action="store_true", help="keep worktrees and builds")
    ap.add_argument("--report-only", metavar="DIR", help="rewrite DIR/REPORT.md from DIR/raw without running anything")
    ap.add_argument("--build-only", metavar="DIR", help="build every variant and put the binaries and a manifest in DIR")
    ap.add_argument("--from-bin", metavar="DIR", help="run the binaries of a --build-only DIR (no git, no compiler)")
    a = ap.parse_args()

    def manifest_of(d):
        path = os.path.join(d, "manifest.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        return None

    if a.from_bin:
        d = os.path.abspath(a.from_bin)
        variants = manifest_of(d)["variants"]
        exes = {}
        for v in variants:
            sub = os.path.join(d, "bin", v["sha"][:10])
            exes[v["sha"]] = {b: os.path.join(sub, f) for b, f in
                              (("cpu", "cpu.exe"), ("e2e", "e2e.exe"), ("test", "test.exe"))
                              if os.path.exists(os.path.join(sub, f))}
        raw = os.path.join(d, "raw")
        os.makedirs(raw, exist_ok=True)
        results, load_log, failures = run_all(variants, exes, a, raw)
        report, ok = write_report(a, variants, results, load_log, failures, raw)
        with open(os.path.join(d, "REPORT.md"), "w", encoding="utf-8") as fh:
            fh.write(report)
        print(f"\nreport: {os.path.join(d, 'REPORT.md')}")
        return 0 if ok else 1

    if a.report_only and manifest_of(a.report_only):
        variants = manifest_of(a.report_only)["variants"]
    else:
        variants = [parse_variant(s) for s in (a.variant or DEFAULT_VARIANTS)]
        for v in variants:
            v["sha"] = git("rev-parse", "--verify", v["ref"] + "^{commit}")
            v["subject"] = git("log", "-1", "--format=%s", v["sha"])

    if a.report_only:
        raw = os.path.join(a.report_only, "raw")
        results, load_log = load_raw(raw)
        report, ok = write_report(a, variants, results, load_log, [], raw)
        with open(os.path.join(a.report_only, "REPORT.md"), "w", encoding="utf-8") as fh:
            fh.write(report)
        print(f"report: {os.path.join(a.report_only, 'REPORT.md')}")
        return 0 if ok else 1

    if a.build_only:
        d = os.path.abspath(a.build_only)
        os.makedirs(os.path.join(d, "bin"), exist_ok=True)
        work = a.work or tempfile.mkdtemp(prefix="vmx-perf-")
        log = os.path.join(d, "build.log")
        refs = {}
        for v in variants:
            refs.setdefault(v["sha"], set()).add(v["kind"])
        try:
            for sha, kinds in refs.items():
                print(f"build {sha[:10]} ({', '.join(sorted(kinds))})", flush=True)
                exe = build(sha, sha, kinds, work, log)
                sub = os.path.join(d, "bin", sha[:10])
                os.makedirs(sub, exist_ok=True)
                for b, path in exe.items():
                    shutil.copy2(path, os.path.join(sub, b + ".exe"))
        finally:
            if not a.keep:
                for sha in refs:
                    git("worktree", "remove", "--force", os.path.join(work, sha[:10]), check=False)
                git("worktree", "prune", check=False)
                shutil.rmtree(work, ignore_errors=True)
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"built": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "built_on": platform.node(),
                       "variants": variants}, fh, indent=1)
        shutil.copy2(os.path.abspath(__file__), os.path.join(d, "run_matrix.py"))
        print(f"binaries: {d}")
        return 0

    stamp = datetime.datetime.now().strftime("%Y-%m-%d-%H%M")
    out = a.out or os.path.join(HERE, "results", stamp)
    raw = os.path.join(out, "raw")
    os.makedirs(raw, exist_ok=True)
    work = a.work or tempfile.mkdtemp(prefix="vmx-perf-")
    log = os.path.join(out, "build.log")

    refs = {}
    for v in variants:
        refs.setdefault(v["sha"], set()).add(v["kind"])

    try:
        exes = {}
        for sha, kinds in refs.items():
            print(f"build {sha[:10]} ({', '.join(sorted(kinds))})", flush=True)
            exes[sha] = build(sha, sha, kinds, work, log)
        results, load_log, failures = run_all(variants, exes, a, raw)
    finally:
        if not a.keep:
            for sha in refs:
                git("worktree", "remove", "--force", os.path.join(work, sha[:10]), check=False)
            git("worktree", "prune", check=False)
            shutil.rmtree(work, ignore_errors=True)

    report, ok = write_report(a, variants, results, load_log, failures, raw)
    path = os.path.join(out, "REPORT.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nreport: {path}")
    return 0 if ok else 1


def write_report(a, variants, results, load_log, failures, raw=None):
    L = []
    ok = not failures
    cpu_of = {}  # variant name -> name whose cpu run covers it (same sha)
    seen = {}
    for v in variants:
        cpu_of[v["name"]] = seen.setdefault(v["sha"], v["name"])
    cpu_names = [v["name"] for v in variants if cpu_of[v["name"]] == v["name"]]
    hyb = [v for v in variants if v["kind"] != "cpu"]

    def per_pass(name, bench, prefix):
        return [table(tables(t), prefix) for t in results.get((name, bench), [])]

    def agg(tbls, key, col):
        vals = [num(t.get(key, [None] * 20)[col]) for t in tbls if key in t]
        vals = [x for x in vals if x is not None]
        if not vals:
            return None, False
        m = statistics.mean(vals)
        spread = (max(vals) / min(vals) - 1.0) if min(vals) > 0 else 0.0
        return m, spread > SPREAD_FLAG

    # A commit's CPU bench runs once per pass under whichever of its variants comes first in that
    # pass's order, so gather the CPU runs of all variants that share the commit.
    cpu_t = {}
    for n in cpu_names:
        tbls = []
        for v in variants:
            if cpu_of[v["name"]] == n:
                tbls += [table(tables(t), "CPU codec") for t in results.get((v["name"], "cpu"), [])]
        cpu_t[n] = tbls
    enc_t = {v["name"]: per_pass(v["name"], "e2e", "Encode") for v in hyb}
    dec_t = {v["name"]: per_pass(v["name"], "e2e", "Decode") for v in hyb}
    prc_t = {v["name"]: per_pass(v["name"], "e2e", "Process CPU") for v in hyb}
    gts_t = {v["name"]: per_pass(v["name"], "e2e", "GPU execution") for v in hyb}
    keys = []
    for tbls in cpu_t.values():
        for t in tbls:
            for k in t:
                if k not in keys:
                    keys.append(k)

    # 10-bit (P216, PA16): CPU codec only, own key list; empty for raw output that predates the 10-bit table.
    cpu10_t = {}
    for n in cpu_names:
        tbls = []
        for v in variants:
            if cpu_of[v["name"]] == n:
                tbls += [table(tables(t), "10-bit CPU codec") for t in results.get((v["name"], "cpu"), [])]
        cpu10_t[n] = [x for x in tbls if x]
    keys10 = []
    for tbls in cpu10_t.values():
        for tb in tbls:
            for k in tb:
                if k not in keys10:
                    keys10.append(k)

    device = ""
    for texts in results.values():
        for t in texts:
            m = re.search(r"^Vulkan device: (.+)$", t, re.M)
            if m:
                device = m.group(1)
    host = {}
    if raw and os.path.exists(os.path.join(raw, "host.txt")):
        with open(os.path.join(raw, "host.txt"), encoding="utf-8") as fh:
            for line in fh:
                k, _, v = line.partition(": ")
                host[k.strip()] = v.strip()
    L.append("# libvmx performance matrix\n")
    L.append(f"- Date: {host.get('Date') or datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    L.append(f"- GPU: {device or host.get('GPU') or 'n/a'}" + (f" (driver: {host['GPU']})" if host.get("GPU") else "")
             + f"; CPU: {host.get('CPU') or platform.processor() or platform.machine()}; OS: {host.get('OS') or platform.platform()}")
    L.append(f"- {host.get('Settings') or f'{a.threads} threads, {a.iters} iterations, {a.passes} passes'} "
             f"per instance, OMT_SQ, quality 85, alternating order; values are the mean of the passes, "
             f"`*` marks a spread over {SPREAD_FLAG:.0%} between passes")
    if host.get("OS", platform.system()).startswith("Linux"):
        L.append("- Every version built with the flags of tests/CMakeLists.txt"
                 + (f" and CXXFLAGS={os.environ['CXXFLAGS']}" if os.environ.get("CXXFLAGS") else "") + "\n")
    else:
        L.append("- Every version built with the flags of tests/CMakeLists.txt (MSVC /O2, vmxcodec_avx2.cpp with /arch:AVX2)\n")

    L.append("## Variants\n")
    L.append("| Name | Ref | Commit | Kind | Subject |")
    L.append("|---|---|---|---|---|")
    for v in variants:
        L.append(f"| {v['name']} | {v['ref']} | {v['sha'][:7]} | {v['kind']} | {v['subject']} |")

    L.append("\n## Correctness\n")
    base = cpu_names[0]
    L.append(f"Bitstream and decoded-frame hashes of the CPU codec, against `{base}`:\n")
    L.append("| Variant | Same bitstream | Same decoded frame | Repeatable |")
    L.append("|---|---|---|---|")
    for n in cpu_names:
        sb = so = rp = True
        for p, t in enumerate(cpu_t[n]):
            bt = cpu_t[base][p] if p < len(cpu_t[base]) else {}
            for k in keys:
                if k not in t or k not in bt:
                    sb = so = False
                    continue
                sb &= t[k][5] == bt[k][5]
                so &= t[k][6] == bt[k][6]
                rp &= t[k][7] == "yes"
        ok &= sb and so and rp
        L.append(f"| {n} | {'yes' if sb else 'NO'} | {'yes' if so else 'NO'} | {'yes' if rp else 'NO'} |")
    if keys10:
        # Bitstreams are compared with the first variant. The decoded 16-bit frame is compared with the second
        # variant (the first one after the baseline), because the 16-bit IDCT rounding fix is the one approved
        # change of 16-bit decoded output (docs/optimization-log.md); the baseline's own difference is reported, not failed.
        ref16 = cpu_names[1] if len(cpu_names) > 1 else base
        L.append(f"\n10-bit (P216, PA16) CPU codec: bitstream against `{base}`, decoded frame against `{ref16}`:\n")
        L.append("| Variant | Same bitstream | Same decoded frame | Repeatable |")
        L.append("|---|---|---|---|")
        for n in cpu_names:
            sb = so = rp = True
            for p, tb in enumerate(cpu10_t[n]):
                bt = cpu10_t[base][p] if p < len(cpu10_t[base]) else {}
                rt = cpu10_t[ref16][p] if p < len(cpu10_t[ref16]) else {}
                for k in keys10:
                    if k not in tb or k not in bt or k not in rt:
                        sb = so = False
                        continue
                    sb &= tb[k][5] == bt[k][5]
                    so &= tb[k][6] == rt[k][6]
                    rp &= tb[k][7] == "yes"
            expected_diff = n == base and base != ref16
            ok &= sb and rp and (so or expected_diff)
            L.append(f"| {n} | {'yes' if sb else 'NO'} | {'yes' if so else ('differs (approved 16-bit IDCT rounding fix)' if expected_diff else 'NO')} | {'yes' if rp else 'NO'} |")
    L.append("\nvmx_vulkan_hybrid_test of each hybrid commit (run once):\n")
    for v in hyb:
        for t in results.get((v["name"], "test"), []):
            lines = t.splitlines()
            npass = sum(1 for x in lines if x.startswith("PASS"))
            nfail = sum(1 for x in lines if x.startswith("FAIL"))
            verdict = next((x for x in lines if "TESTS PASSED" in x or "FAIL" in x.upper() and x.startswith("ALL")), "no verdict line")
            ok &= nfail == 0 and "PASSED" in verdict
            L.append(f"- {v['name']}: {npass} PASS, {nfail} FAIL; {verdict.strip()}")
    L.append("\nHybrid runs (the e2e bench compares hybrid and CPU output within each run):\n")
    for v in hyb:
        for p, t in enumerate(results.get((v["name"], "e2e"), []), 1):
            m = re.search(r"^Bit-exact.*$", t, re.M)
            line = m.group(0) if m else "no bit-exact line"
            ok &= bool(m) and line.rstrip().endswith("yes")
            L.append(f"- {v['name']} pass {p}: {line}")
    if failures:
        L.append("\nFailed runs: " + "; ".join(failures))

    def matrix(title, note, cols, ratio=True, rows=None, show_fastest=None):
        """cols: list of (header, function(key) -> (value, flagged)); rows: keys to list (default: the 8-bit keys)."""
        fast = ratio if show_fastest is None else show_fastest
        L.append(f"\n## {title}\n")
        if note:
            L.append(note + "\n")
        L.append("| Size | Content | Fmt | " + " | ".join(h for h, _ in cols) + (" | Fastest mode of the newest commit |" if fast else " |"))
        L.append("|---|---|---|" + "---:|" * len(cols) + ("---|" if fast else ""))
        sums = [0.0] * len(cols)
        have = [True] * len(cols)
        for k in (keys if rows is None else rows):
            cells, vals = [], []
            for i, (_, f) in enumerate(cols):
                val, flag = f(k)
                if val is None:
                    have[i] = False
                else:
                    sums[i] += val
                    if cols[i][0] in latest_cols:
                        vals.append((val, cols[i][0]))
                cells.append(fmt(val) + ("*" if flag else ""))
            fastest = (" | " + min(vals)[1]) if fast and vals else ""
            L.append(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(cells) + fastest + " |")
        L.append("| **Sum** | | | " + " | ".join(f"**{s:.2f}**" if h else "-" for s, h in zip(sums, have)) + (" | |" if fast else " |"))
        ref = sums[0] if have[0] else None
        if ratio and ref:
            L.append("| **vs first column** | | | " + " | ".join(
                f"{ref / s:.2f}x" if h and s > 0 else "-" for s, h in zip(sums, have)) + (" | |" if fast else " |"))

    cpu_col = lambda n, c: (lambda k: agg(cpu_t[n], k, c))
    e2e_col = lambda tbl, n, c: (lambda k: agg(tbl[n], k, c))
    # cpu table cells after fmt: 0 stream MB, 1 enc wall, 2 enc cpu, 3 dec wall, 4 dec cpu
    # encode cells: 0 MB, 1 gpu-src cpu, 2 gpu-src hyb, 3 x, 4 ram-src cpu, 5 ram-src hyb, 6 x, 7 wait, 8 entropy, 9 readback, 10 upload
    # decode cells: 0 gpu-dst cpu, 1 hyb, 2 x, 3 ram-dst cpu, 4 hyb, 5 x, 6 wait, 7 entropy, 8 upload, 9 readback
    # process cells: 0 enc gpu-src cpu, 1 hyb, 2 enc ram cpu, 3 hyb, 4 dec gpu cpu, 5 hyb, 6 dec ram cpu, 7 hyb
    last = hyb[0]["name"] if hyb else None
    for v in hyb:
        if v["kind"] == "hybrid":
            last = v["name"]
    # "Fastest" compares only the modes of the newest commit (its CPU codec and its hybrid runs).
    latest_sha = next((v["sha"] for v in variants if v["name"] == last), variants[-1]["sha"])
    ln = cpu_of[next(v["name"] for v in variants if v["sha"] == latest_sha)]
    latest_cols = {f"{ln} CPU", f"{ln} CPU + readback", f"{ln} CPU + upload"} | {
        f"{v['name']} hybrid" for v in hyb if v["sha"] == latest_sha}

    matrix("Encode, frame in a host-visible staging buffer: wall ms per frame",
           "CPU columns: the CPU codec of that version. Hybrid columns: DMA upload from a Vulkan host-visible staging buffer that already holds the frame, then hybrid encode. Copying a frame from ordinary system memory into that staging buffer is not included. Measured single-threaded on a Ryzen 9 9950X3D system, that copy takes about 0.2 ms at 1080p and 1.05 ms at 4K with a rotating 4-frame source pool (0.11 and 0.8 ms with one repeated frame). Add it to the hybrid columns when the producer cannot write into the staging buffer directly.",
           [(f"{n} CPU", cpu_col(n, 1)) for n in cpu_names] +
           [(f"{v['name']} hybrid", e2e_col(enc_t, v["name"], 5)) for v in hyb])

    if last:
        def derived(n, cpu_c, add_tbl, add_c):
            def f(k):
                c, fl = agg(cpu_t[n], k, cpu_c)
                x, fl2 = agg(add_tbl[last], k, add_c)
                return (None, False) if c is None or x is None else (c + x, fl or fl2)
            return f
        matrix("Encode, frame already on the GPU: wall ms per frame",
               f"CPU columns are derived: that version's CPU encode plus the frame readback measured in `{last}`.",
               [(f"{n} CPU + readback", derived(n, 1, enc_t, 9)) for n in cpu_names] +
               [(f"{v['name']} hybrid", e2e_col(enc_t, v["name"], 2)) for v in hyb])
        matrix("Encode, process CPU time ms per frame (all threads), frame in a host-visible staging buffer", "",
               [(f"{n} CPU", cpu_col(n, 2)) for n in cpu_names] +
               [(f"{v['name']} hybrid", e2e_col(prc_t, v["name"], 3)) for v in hyb])
        matrix("Decode, frame to a host-visible staging buffer: wall ms per frame",
               "Hybrid columns: hybrid decode, then readback into a host-visible staging buffer. The final copy from that buffer to ordinary memory is not included.",
               [(f"{n} CPU", cpu_col(n, 3)) for n in cpu_names] +
               [(f"{v['name']} hybrid", e2e_col(dec_t, v["name"], 4)) for v in hyb])
        matrix("Decode, frame to the GPU: wall ms per frame",
               f"CPU columns are derived: that version's CPU decode plus the upload measured in `{last}`.",
               [(f"{n} CPU + upload", derived(n, 3, dec_t, 8)) for n in cpu_names] +
               [(f"{v['name']} hybrid", e2e_col(dec_t, v["name"], 1)) for v in hyb])
        matrix("Hybrid encode, GPU wait and CPU entropy: ms per frame (frame on the GPU)", "",
               [(f"{v['name']} wait", e2e_col(enc_t, v["name"], 7)) for v in hyb] +
               [(f"{v['name']} entropy", e2e_col(enc_t, v["name"], 8)) for v in hyb], ratio=False)
        if any(gts_t[v["name"]] and any(t for t in gts_t[v["name"]]) for v in hyb):
            gv = [v for v in hyb if any(t for t in gts_t[v["name"]])]
            matrix("GPU execution time per frame, ms (timestamp queries)", "",
                   [(f"{v['name']} DCT", e2e_col(gts_t, v["name"], 0)) for v in gv] +
                   [(f"{v['name']} entropy", e2e_col(gts_t, v["name"], 1)) for v in gv] +
                   [(f"{v['name']} IDCT", e2e_col(gts_t, v["name"], 2)) for v in gv], ratio=False)

    if not last:
        # CPU-only runs (no hybrid variant): still report the CPU decode.
        matrix("Decode, wall ms per frame", "CPU columns: the CPU codec of that version (LoadFrom + decode).",
               [(f"{n} CPU", cpu_col(n, 3)) for n in cpu_names], show_fastest=False)

    if keys10:
        note10 = ("CPU codec only: the hybrid Vulkan path has no 16-bit input. Frames are the four contents converted to BT.709 4:2:2 "
                  "at 10-bit precision and stored in the top 10 bits of 16-bit words (P216: Y + UV, 4 bytes per pixel; PA16 adds an alpha plane, "
                  "6 bytes per pixel); every content except graphics carries 2 bits of dither. Encode = encode + SaveTo, decode = LoadFrom + decode.")
        matrix("10-bit encode, P216 and PA16: wall ms per frame", note10,
               [(f"{n} CPU", (lambda n: lambda k: agg(cpu10_t[n], k, 1))(n)) for n in cpu_names], rows=keys10, show_fastest=False)
        matrix("10-bit decode, P216 and PA16: wall ms per frame", "",
               [(f"{n} CPU", (lambda n: lambda k: agg(cpu10_t[n], k, 3))(n)) for n in cpu_names], rows=keys10, show_fastest=False)
        matrix("10-bit encode and decode, process CPU time ms per frame (all threads)", "",
               [(f"{cpu_names[-1]} encode", lambda k: agg(cpu10_t[cpu_names[-1]], k, 2)),
                (f"{cpu_names[-1]} decode", lambda k: agg(cpu10_t[cpu_names[-1]], k, 4))], ratio=False, rows=keys10)

    L.append("\n## Calibration\n")
    L.append("The CPU bench against the CPU columns of the e2e bench built from the same commit "
             "(sum over all cases; 1.00 means the two harnesses measure the same thing):\n")
    L.append("| Variant | Encode ratio | Decode ratio |")
    L.append("|---|---:|---:|")
    for v in hyb:
        n = cpu_of[v["name"]]
        se = sum((agg(cpu_t[n], k, 1)[0] or 0) for k in keys)
        sd = sum((agg(cpu_t[n], k, 3)[0] or 0) for k in keys)
        ee = sum((agg(enc_t[v["name"]], k, 4)[0] or 0) for k in keys)
        ed = sum((agg(dec_t[v["name"]], k, 3)[0] or 0) for k in keys)
        L.append(f"| {v['name']} | {fmt(se / ee if ee else None)} | {fmt(sd / ed if ed else None)} |")

    L.append("\n## Runs\n")
    L.append("| Pass | Variant | Bench | GPU util, temp before | Start | Seconds | Exit |")
    L.append("|---|---|---|---|---|---:|---:|")
    for p, n, b, s, t, secs, rc in load_log:
        L.append(f"| {p} | {n} | {b} | {s} | {t} | {secs:.0f} | {rc} |")
    L.append("\nRaw output of every run is in `raw/`.")
    return "\n".join(L) + "\n", ok


if __name__ == "__main__":
    sys.exit(main())
