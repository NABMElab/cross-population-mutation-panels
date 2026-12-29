# cross-population-mutation-panels
Analysis code and ranked plex lists for compact mutation panel design across 14 cohorts and seven cancer types.

This repository contains the [analysis code](code/) and [final ranked plex lists](plex-list/) for *Cross-Population Cancer Genomics Guides Compact Mutation Panel Design: A Retrospective Computational Study*.

Each of the 14 lists ranks 30-bp coding regions (plexes) by patient coverage in one cohort. 

## Usage

Run this command from the repository root with Python 3.12. No additional packages are required.

```bash
python code/lists.py ../plex-results
```

## Data availability

Raw mutation data generated in our previous studies are available from the corresponding author upon reasonable request.
