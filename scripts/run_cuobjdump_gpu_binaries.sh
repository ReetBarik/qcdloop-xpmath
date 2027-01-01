#!/usr/bin/env bash
# Static cuobjdump inspection of the current B300 and B200 direct binaries.
# Records resource usage, register counts, spill evidence, and SASS mix.
# Runs on the login node. Does not submit jobs or ssh. Does not need a GPU.
#
# Usage (login node):
#   scripts/run_cuobjdump_gpu_binaries.sh
#
# Defaults:
#   B300 binaries: $WORK/build-gb300
#   B200 binaries: $WORK/build-gb200
#   cuobjdump:     /soft/compilers/cuda/cuda-13.3.1/bin/cuobjdump
# Writes dumps and summaries under $WORK/cuobjdump_pin/.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export REPO_ROOT
# shellcheck source=/dev/null
source "$REPO_ROOT/pins.env"
if [[ -f "$REPO_ROOT/config.sh" ]]; then
  # shellcheck source=/dev/null
  source "$REPO_ROOT/config.sh"
else
  echo "ERROR: copy config.sh.example to config.sh and edit paths" >&2
  exit 1
fi

CUOBJDUMP="${CUOBJDUMP:-/soft/compilers/cuda/cuda-13.3.1/bin/cuobjdump}"
OUT="${CUOBJDUMP_OUT:-$WORK/cuobjdump_pin}"
B300_BUILD="${B300_BUILD:-$WORK/build-gb300}"
B200_BUILD="${B200_BUILD:-$WORK/build-gb200}"

if [[ ! -x "$CUOBJDUMP" ]]; then
  echo "ERROR: cuobjdump not found at $CUOBJDUMP" >&2
  exit 1
fi

mkdir -p "$OUT"

# gpu|backend|exe
RUNS=(
  "B300|double|$B300_BUILD/boxGPU_test_direct"
  "B300|ff_fast|$B300_BUILD/boxGPU_test_direct_ff_fast"
  "B300|tf_fast|$B300_BUILD/boxGPU_test_direct_tf_fast"
  "B300|qf_fast|$B300_BUILD/boxGPU_test_direct_qf_fast"
  "B300|dd_fast|$B300_BUILD/boxGPU_test_direct_dd_fast"
  "B200|double|$B200_BUILD/boxGPU_test_direct"
  "B200|ff_fast|$B200_BUILD/boxGPU_test_direct_ff_fast"
  "B200|tf_fast|$B200_BUILD/boxGPU_test_direct_tf_fast"
  "B200|qf_fast|$B200_BUILD/boxGPU_test_direct_qf_fast"
  "B200|dd_fast|$B200_BUILD/boxGPU_test_direct_dd_fast"
)

echo "hostname=$(hostname)"
echo "uname=$(uname -m)"
echo "QCDLOOP_SHA=$QCDLOOP_SHA"
echo "CUOBJDUMP=$CUOBJDUMP"
"$CUOBJDUMP" --version | head -4
echo "OUT=$OUT"
echo "B300_BUILD=$B300_BUILD"
echo "B200_BUILD=$B200_BUILD"
echo "campaign_start=$(date -Is)"

failed=0
for spec in "${RUNS[@]}"; do
  IFS='|' read -r gpu backend exe <<<"$spec"
  dest="$OUT/$gpu/$backend"
  mkdir -p "$dest"
  echo "DUMP_START gpu=$gpu backend=$backend exe=$exe $(date -Is)"
  if [[ ! -f "$exe" ]]; then
    echo "MISSING_EXE $exe" | tee "$dest/status"
    failed=1
    continue
  fi
  file "$exe" >"$dest/file.txt" || true
  set +e
  "$CUOBJDUMP" -lelf "$exe" >"$dest/lelf.txt" 2>"$dest/lelf.stderr"
  rc_elf=$?
  "$CUOBJDUMP" -res-usage "$exe" >"$dest/res_usage.txt" 2>"$dest/res_usage.stderr"
  rc_res=$?
  "$CUOBJDUMP" -symbols "$exe" >"$dest/symbols.txt" 2>"$dest/symbols.stderr"
  rc_sym=$?
  "$CUOBJDUMP" -sass "$exe" >"$dest/sass.txt" 2>"$dest/sass.stderr"
  rc_sass=$?
  set -e
  echo "lelf_rc=$rc_elf res_rc=$rc_res symbols_rc=$rc_sym sass_rc=$rc_sass" >"$dest/dump_rc.txt"
  if [[ $rc_res -ne 0 || $rc_sass -ne 0 ]]; then
    echo "DUMP_FAIL gpu=$gpu backend=$backend res_rc=$rc_res sass_rc=$rc_sass" | tee "$dest/status"
    failed=1
    continue
  fi
  echo "OK gpu=$gpu backend=$backend" | tee "$dest/status"
  echo "DUMP_END gpu=$gpu backend=$backend $(date -Is)"
done

python3 - "$OUT" <<'PY'
from __future__ import print_function
import collections
import os
import re
import sys

out = sys.argv[1]
gpus = ["B300", "B200"]
backends = ["double", "ff_fast", "tf_fast", "qf_fast", "dd_fast"]

func_re = re.compile(r"^\s*Function\s*:\s*(\S+)")
res_func_re = re.compile(r"^\s*Function\s+(\S+):")
res_line_re = re.compile(
    r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)"
)
# SASS lines look like: /*00a0*/  FFMA R0, R1, R2, R3 ;
sass_op_re = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@\S+\s+)?([A-Z][A-Z0-9_.]*)")

fp32_ops = set([
    "FADD", "FMUL", "FFMA", "FSET", "FSETP", "FMNMX", "FSEL", "FCHK",
    "F2F", "F2I", "I2F", "MUFU", "FADD32I", "FMUL32I", "FFMA32I",
])
fp64_ops = set([
    "DADD", "DMUL", "DFMA", "DSET", "DSETP", "DMNMX", "DSEL",
    "F2F",  # counted separately below when .F64 appears
    "DADD32I", "DMUL32I", "DFMA32I",
])
spill_store_ops = set(["STL", "STL_64", "STL_128", "ASTL"])
spill_load_ops = set(["LDL", "LDL_64", "LDL_128", "ALDL"])


def classify_op(op, line):
    base = op.split(".")[0]
    is_fp64 = base in ("DADD", "DMUL", "DFMA", "DSET", "DSETP", "DMNMX", "DSEL")
    is_fp32 = base in ("FADD", "FMUL", "FFMA", "FSET", "FSETP", "FMNMX", "FSEL", "FCHK", "MUFU")
    if base == "F2F":
        if "F64" in line or ".F64" in op:
            is_fp64 = True
        else:
            is_fp32 = True
    if base in ("F2I", "I2F"):
        if "F64" in line or "F64" in op:
            is_fp64 = True
        else:
            is_fp32 = True
    return base, is_fp32, is_fp64


def parse_res_usage(path):
    rows = []
    current = None
    arch = None
    with open(path) as handle:
        for line in handle:
            if line.startswith("arch = "):
                arch = line.split("=", 1)[1].strip()
            m = res_func_re.match(line)
            if m:
                current = m.group(1)
                continue
            m = res_line_re.search(line)
            if m and current:
                rows.append({
                    "arch": arch,
                    "function": current,
                    "reg": int(m.group(1)),
                    "stack": int(m.group(2)),
                    "shared": int(m.group(3)),
                    "local": int(m.group(4)),
                })
                current = None
    return rows


def parse_sass(path):
    functions = collections.OrderedDict()
    current = None
    with open(path, errors="replace") as handle:
        for line in handle:
            m = func_re.match(line)
            if m:
                current = m.group(1)
                functions[current] = {
                    "inst": 0,
                    "fp32": 0,
                    "fp64": 0,
                    "spill_st": 0,
                    "spill_ld": 0,
                    "ops": collections.Counter(),
                }
                continue
            if current is None:
                continue
            m = sass_op_re.search(line)
            if not m:
                continue
            op = m.group(1)
            base, is_fp32, is_fp64 = classify_op(op, line)
            rec = functions[current]
            rec["inst"] += 1
            rec["ops"][base] += 1
            if is_fp32:
                rec["fp32"] += 1
            if is_fp64:
                rec["fp64"] += 1
            if base in spill_store_ops or base.startswith("STL"):
                rec["spill_st"] += 1
            if base in spill_load_ops or base.startswith("LDL"):
                rec["spill_ld"] += 1
    return functions


summary_rows = []
kernel_rows = []
mix_rows = []

for gpu in gpus:
    for backend in backends:
        dest = os.path.join(out, gpu, backend)
        res_path = os.path.join(dest, "res_usage.txt")
        sass_path = os.path.join(dest, "sass.txt")
        if not os.path.isfile(res_path) or not os.path.isfile(sass_path):
            summary_rows.append({
                "gpu": gpu,
                "backend": backend,
                "status": "missing_dump",
            })
            continue
        res = parse_res_usage(res_path)
        sass = parse_sass(sass_path)
        nfunc = len(res)
        regs = [r["reg"] for r in res] or [0]
        stacks = [r["stack"] for r in res] or [0]
        locals_ = [r["local"] for r in res] or [0]
        inst = sum(v["inst"] for v in sass.values())
        fp32 = sum(v["fp32"] for v in sass.values())
        fp64 = sum(v["fp64"] for v in sass.values())
        spill_st = sum(v["spill_st"] for v in sass.values())
        spill_ld = sum(v["spill_ld"] for v in sass.values())
        op_counter = collections.Counter()
        for v in sass.values():
            op_counter.update(v["ops"])
        arch = res[0]["arch"] if res else ""
        summary_rows.append({
            "gpu": gpu,
            "backend": backend,
            "status": "ok",
            "arch": arch,
            "n_functions": nfunc,
            "n_sass_functions": len(sass),
            "reg_min": min(regs),
            "reg_max": max(regs),
            "reg_mean": (sum(regs) / float(len(regs))) if regs else 0.0,
            "stack_max": max(stacks),
            "local_max": max(locals_),
            "local_nonzero_functions": sum(1 for x in locals_ if x > 0),
            "sass_inst": inst,
            "sass_fp32": fp32,
            "sass_fp64": fp64,
            "sass_spill_st": spill_st,
            "sass_spill_ld": spill_ld,
        })
        for r in res:
            kernel_rows.append({
                "gpu": gpu,
                "backend": backend,
                "arch": r["arch"],
                "function": r["function"],
                "reg": r["reg"],
                "stack": r["stack"],
                "shared": r["shared"],
                "local": r["local"],
            })
        sass_func_path = os.path.join(dest, "sass_function_summary.csv")
        with open(sass_func_path, "w") as handle:
            handle.write("function,inst,fp32,fp64,spill_st,spill_ld\n")
            for name, rec in sass.items():
                handle.write("{},{},{},{},{},{}\n".format(
                    name, rec["inst"], rec["fp32"], rec["fp64"],
                    rec["spill_st"], rec["spill_ld"]))
        mix_path = os.path.join(dest, "sass_opcode_mix.csv")
        with open(mix_path, "w") as handle:
            handle.write("opcode,count\n")
            for op, count in op_counter.most_common():
                handle.write("{},{}\n".format(op, count))
                mix_rows.append((gpu, backend, op, count))

summary_csv = os.path.join(out, "cuobjdump_summary.csv")
with open(summary_csv, "w") as handle:
    cols = [
        "gpu", "backend", "status", "arch", "n_functions", "n_sass_functions",
        "reg_min", "reg_max", "reg_mean", "stack_max", "local_max",
        "local_nonzero_functions", "sass_inst", "sass_fp32", "sass_fp64",
        "sass_spill_st", "sass_spill_ld",
    ]
    handle.write(",".join(cols) + "\n")
    for row in summary_rows:
        handle.write(",".join(str(row.get(c, "")) for c in cols) + "\n")

kernel_csv = os.path.join(out, "cuobjdump_registers.csv")
with open(kernel_csv, "w") as handle:
    handle.write("gpu,backend,arch,reg,stack,shared,local,function\n")
    for row in kernel_rows:
        handle.write("{gpu},{backend},{arch},{reg},{stack},{shared},{local},{function}\n".format(**row))

print("summary={}".format(summary_csv))
print("registers={}".format(kernel_csv))
for row in summary_rows:
    if row.get("status") != "ok":
        print("MISSING {gpu} {backend}".format(**row))
        continue
    print(
        "{gpu} {backend} arch={arch} nfunc={n_functions} "
        "REG={reg_min}-{reg_max} STACK_max={stack_max} LOCAL_max={local_max} "
        "LOCAL_nz={local_nonzero_functions} SASS={sass_inst} "
        "FP32={sass_fp32} FP64={sass_fp64} STL={sass_spill_st} LDL={sass_spill_ld}".format(**row)
    )
PY

echo "summary=$OUT/cuobjdump_summary.csv"
echo "campaign_end=$(date -Is) failed=$failed"
exit "$failed"
