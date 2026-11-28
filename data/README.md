# Data

The original photographs of the project (8,045 JPEG files, about 15 GB) are kept in `data/raw/` on the project
computer, exactly as they came from the phones (only the top-level folders were renamed). Because of their size they
are not stored on GitHub (`data/raw/` is listed in `.gitignore`); to re-run the pipelines, place them in the layout
below. Everything derived from them - the inventory, the splits, all results and a few sample photographs - is in the
repository.

```
data/
├── raw/
│   ├── phase1_biscuits/                  Phase 1 and 2: cookie and biscuit, 10x macro lens
│   │   ├── set1_sep2026/                 first set: Day<N>_10AM | Day<N>_10PM / <item> / <side>   (773 photos)
│   │   └── set2_oct2026/                 second set: Day1+2 | Day3+4 | Day 5+6+7                   (2,421 photos)
│   └── phase3_phase4_socks/              Phase 3 and 4: real and fake Adidas and Jockey socks
│       ├── raghav_cmf_phone1/            CMF by Nothing Phone 1 (Raghav Garg)                     (2,207 photos)
│       │   ├── Adidas and fake adidas/{Adidas, Fake adidas}/{2x, 5x}/
│       │   └── Jockey and fake jockey/{Jockey, Fake jockey}/{3x, 6x, 10x}/
│       └── shashwat_galaxy_s23/          Samsung Galaxy S23 (Shashwat Rajan)                      (2,644 photos)
│           └── {Adidas 2x, Adidas 5x, Fake adidas 2x, ..., Jockey10x, fake jockey3x, ...}/
├── manifest_fakeprod.csv                 one row per sock photograph: path, product, class, zoom, phone, EXIF, statistics
├── splits.csv                            time-block split used for development and testing
└── samples/                              a few small photographs for the web app demo
```

Product, class and zoom level of the sock photographs are parsed from the folder names, so the inner folder names are
kept exactly as captured. The Phase 1 day-stratified splits and image inventory are in
[`../phase1_biscuit_microstructure/data/`](../phase1_biscuit_microstructure/data/) (paths relative to the repository
root).

## Distinct sock photographs per class and zoom level (both phones, after removing exact duplicates)

| Product | Zoom | Real | Fake |
|---|---|---|---|
| Adidas | 2x | 103 | 102 |
| Adidas | 5x | 108 | 103 |
| Jockey | 3x | 406 | 400 |
| Jockey | 6x | 601 | 600 |
| Jockey | 10x | 1,003 | 1,103 |

## Generated (not committed)

The pipelines create resized copies and feature files from `raw/`; they are listed in `.gitignore`:
`data/cache2048/` and `data/features/` (phases 3-4), `phase1_biscuit_microstructure/data/cached_512/` (phase 1) and the
caches in `phase2_multi_condition_experiments/data/` (phase 2).
