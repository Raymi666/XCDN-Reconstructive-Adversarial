# ED-R2 checkpoints

One archive per evaluation split and backbone. Each contains three paired runs (seeds 42, 52 and 62), with joint and refined states from the same training trajectory. Keep these ZIP files intact. The loader reads individual members in memory and verifies them against [the index](../checkpoints.csv).

Ottawa A-D denotes the withheld speed profile. MAFAULDA uses one fixed recording split. No raw recordings are stored here.
