"""Build the pooled NHANES interview extract from NCHS public SAS transports."""

import gzip
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

cache = Path("target/sources")
cache.mkdir(parents=True, exist_ok=True)
frames = []
rows = []
for i, year in enumerate(range(1999, 2019, 2)):
    name = "DEMO" + ("_" + chr(65 + i) if i else "")
    path = cache / (name + ".xpt")
    url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{path.name}"
    if not path.exists():
        urlretrieve(url, path)
    src = pd.read_sas(path)
    rows.append(
        f"| [{year}–{year + 1}]({url}) | {len(src)} | {src.shape[1]} | `{hashlib.sha256(path.read_bytes()).hexdigest()}` |"
    )
    assert (src.RIDAGEYR - src.RIDAGEYR.round()).abs().max() < 1e-10
    weight = src.WTINT4YR / 5 if i < 2 else src.WTINT2YR / 10
    assert src.RIAGENDR.isin([1, 2]).all() and (weight > 0).all()
    frames.append(
        pd.DataFrame(
            {
                "h": src.SDMVSTRA,
                "psu": src.SDMVPSU,
                "weight": weight,
                "age10": src.RIDAGEYR.round().clip(upper=80) / 10,
                "female": src.RIAGENDR - 1,
                "seqn": src.SEQN,
            }
        )
    )
d = pd.concat(frames, ignore_index=True).sort_values(["h", "psu", "seqn"])
assert d.seqn.is_unique and not d.isna().any().any()
d = d.astype({"h": int, "psu": int, "female": int, "seqn": int})
raw = d.to_csv(index=False, lineterminator="\n").encode()
out = Path("data/nhanes.csv.gz")
out.write_bytes(gzip.compress(raw, mtime=0))
print(*rows, sep="\n")
print(
    d.shape,
    d.h.nunique(),
    d.groupby(["h", "psu"]).ngroups,
    hashlib.sha256(raw).hexdigest(),
    hashlib.sha256(out.read_bytes()).hexdigest(),
)
