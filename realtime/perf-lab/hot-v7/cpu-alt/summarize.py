from pathlib import Path
from statistics import median
import csv,collections
p=Path(__file__).resolve().parent
results=collections.defaultdict(list)
for tag in ["trace","random"]:
    for i in [1,2,3]:
        for row in csv.DictReader((p/f"{tag}-{i}.csv").open()):
            results[tag,row["tokens"],row["mode"],row["skipped"],row["variant"]].append(float(row["median_us"]))
print("routing,tokens,mode,skip,base_us,vnni_us,saved_pct")
for k,v in results.items():
    if k[-1]=="0":
        a,b=median(v),median(results[k[:-1]+("1",)])
        print(",".join(k[:-1]),f"{a:.2f},{b:.2f},{100-100*b/a:.2f}",sep=',')
