# Aggregate a rocprofv3 kernel trace (csv) by kernel name: count, total, mean, max. Usage: prof_agg.py trace_kernel_trace.csv
import csv, collections, re, sys
rows = list(csv.DictReader(open(sys.argv[1])))
agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
for r in rows:
    n = re.sub(r"_[0-9]+$", "", re.sub(r"\(.*", "", r["Kernel_Name"]))[:70]
    d = (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e6
    a = agg[n]; a[0] += 1; a[1] += d; a[2] = max(a[2], d)
print("total kernel ms", round(sum(a[1] for a in agg.values()), 1), "kernels", len(rows))
for n, a in sorted(agg.items(), key=lambda t: -t[1][1])[:30]:
    print(f"{a[1]:10.1f} ms {a[0]:7d} x {a[1]/a[0]:9.3f} ms  max {a[2]:8.2f}  {n}")
