# Seattle freeway traffic speeds

The bundled BKMF example pairs one month of hourly freeway speeds with a sensor graph. Each row of the speed matrix refers to the same sensor as the corresponding row and column of the adjacency matrix. The original loop-detector data are described in the [Seattle Loop Data project](https://github.com/zhiyongc/Seattle-Loop-Data) and the hourly modeling experiment in the [BKMF paper](https://doi.org/10.1109/TITS.2022.3161792).

| MATLAB file | Variable | Dimensions | Meaning |
| --- | --- | --- | --- |
| [sedata_amonth_matrix.mat](traffic/seattle/sedata_amonth_matrix.mat) | `data_matrix` | 323 × 720 | Traffic speed in mph, with 24 hourly values per day for 30 days |
| [seattle_adj.mat](traffic/seattle/seattle_adj.mat) | `A` | 323 × 323 | Symmetric binary sensor adjacency with ones on the diagonal |

All 232,560 speed entries in this copy are finite and positive. The example generates the training and evaluation masks when it runs. `load_seattle(quick=True)` selects the first 12 sensors and 48 hours and extracts the matching 12 × 12 adjacency submatrix.
