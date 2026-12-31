# Empirical data

Verified 2026-12-31. Counts exclude headers. Hashes are SHA-256 of file bytes.

| File | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| nhanes.csv.gz | 101316 | 6 | `b65ff947ada2159c50207ef53e232f3af9279d2b54d566bbde4fdd7405611228` |
| nhanes.csv (decompressed) | 101316 | 6 | `5b02eeb5254b65211c45ac5992e0b855cc8d7f1c39574521ac8d4edf34f520bc` |
| sipp1991_401k.csv | 9915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| flchain.csv | 7874 | 5 | `7149e255a96e0d22759c7b05ef65b00f28f1495187f15adb15871de7d63b3976` |

## NHANES interviews, 1999–2018

[CDC/NCHS demographic codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm) and [combining survey cycles](https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx). All interviewed records across ten releases, sorted by masked stratum, masked PSU and unique participant ID. No resampling. Run `python benchmarks/extract.py` with pandas from the repository root to rebuild. Gzip headers or compression may vary by platform. Compare the decompressed digest.

The extract retains SDMVSTRA as h, SDMVPSU as psu and SEQN as seqn. Weight is WTINT4YR / 5 for 1999–2002 and WTINT2YR / 10 thereafter. Female equals RIAGENDR minus one. Age10 is RIDAGEYR capped uniformly at 80 years and divided by ten. The extractor checks integer ages before rounding negligible SAS transport conversion errors at zero. The pooled estimate describes the combined period and does not estimate a trend.

| NCHS SAS transport | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| [1999–2000](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/DEMO.xpt) | 9965 | 144 | `a17bd1ebfd6007b8dc93f16259cb090678eb6c467a39363b7e932bba15febf89` |
| [2001–2002](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/DEMO_B.xpt) | 11039 | 37 | `6458dc2307cee244ab6ba26f70ec78c7b842ffc68e668bc43f0ab6b9737937d9` |
| [2003–2004](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/DEMO_C.xpt) | 10122 | 44 | `2a2fdb88263337bfa06f0516bfb419631595f0a0ee88fb96069bed13d1857c6f` |
| [2005–2006](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/DEMO_D.xpt) | 10348 | 43 | `bf9cc79cce501b2fbe5aa8d5b403b618548d02d4aefeb528335cdd9f4c40a3af` |
| [2007–2008](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/DEMO_E.xpt) | 10149 | 43 | `02b8e97703d04bc99769c751881bece51ac9ba68cf18a2992a45d3bdfb856147` |
| [2009–2010](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/DEMO_F.xpt) | 10537 | 43 | `78c4d4a6e5eafa9da3bbb24a90d140fef5d8c0cda932a7ff8ee609288d4fae07` |
| [2011–2012](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/DEMO_G.xpt) | 9756 | 48 | `eaf0525d1952626885af3e935415a1f66ad62c18698080e7354789c125af252d` |
| [2013–2014](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/DEMO_H.xpt) | 10175 | 47 | `f8f0cbb3085a323d4cde22349b164878fea1e64dbc404e65b5815c7816b547d7` |
| [2015–2016](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/DEMO_I.xpt) | 9971 | 47 | `c9297c6c37ae8f78f29be9568fa2a03cf3b112616a39afee04030fc775a66a0d` |
| [2017–2018](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt) | 9254 | 46 | `c0b46e0345ea19404928656277c8b0d10b0cca348a9b2fe4fc3c67e8b7ee73ec` |

## SIPP 1991, 401(k)

Byte copy of the staged `sipp1991_401k.csv`. All 14 columns match the same-named columns of [hdm pension](https://rdrr.io/cran/hdm/man/pension.html) after lexicographic row sorting, including multiplicities. The [R data file](https://raw.githubusercontent.com/cran/hdm/master/data/pension.rda) has 9,915 rows and 44 columns, SHA-256 `5c279644a2cc19af43ad6e15d6f70eb7ec4868103855dc6dfbba5766a6e49970`. The staged file preserves its original row order. No design variables are imputed.

## Olmsted County free light chain cohort

[R survival 3.8.12, flchain](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/flchain.html). Blood sample years 1995–2003. All rows from the distributed 11-column sample. Follow-up is in days, including three zero-day observations. Export from R with

```r
write.csv(survival::flchain[c("age","sex","sample.yr","futime","death")],
          "data/flchain.csv", row.names=FALSE, quote=FALSE)
```
