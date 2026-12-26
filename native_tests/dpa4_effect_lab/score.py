#!/usr/bin/env python3
"""Score the native, unrounded errors. Only the supplied split is accessed."""
import csv
import math
from pathlib import Path
import sys
def frame_metrics(path):
    with open(path) as f:
        header=next(f).split()
        for expected,row in enumerate(f):
            vals=list(map(float,row.split()))
            assert len(vals)==len(header) and vals[0]==expected and all(map(math.isfinite,vals))
            yield dict(zip(header,vals))
def metrics(rows):
    count=len(rows)
    n=sum(v["n"] for v in rows)
    return dict(frames=count,atoms=int(n),
        E=1e3*sum(abs(q['e'])*q['n'] for q in rows)/n,
        F=1e3*sum(q['fsum'] for q in rows)/(3*n),
        S=sum(q['wsum'] for q in rows)/(6*count),
        Er=1e3*math.sqrt(sum(q['e']**2*q['n'] for q in rows)/n),
        Fr=1e3*math.sqrt(sum(q['fsq'] for q in rows)/(3*n)),
        Sr=math.sqrt(sum(q['wsq'] for q in rows)/(6*count)),
        us=sum(q['usec'] for q in rows)/n)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        path=Path(arg)
        print(str(path),*(f"{k}={v:.5f}" if k not in ('frames','atoms') else f'{k}={int(v)}' for k,v in metrics(list(frame_metrics(path))).items()))
