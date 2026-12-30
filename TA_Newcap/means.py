from pathlib import Path
import json,statistics,sys
base=Path(__file__).resolve().parent/("out" if "--live" in sys.argv else "reference")
runs=[json.loads((base/f"{s}.json").read_text()) for s in range(206,209)]
for h in (0,1):
    print("Hull",h)
    for k in runs[0][h]:
        if k=="hull":continue
        vals=[r[h][k] for r in runs]
        print(f"{k:8} {statistics.mean(vals):.6f} +/- {statistics.stdev(vals):.6f}")
