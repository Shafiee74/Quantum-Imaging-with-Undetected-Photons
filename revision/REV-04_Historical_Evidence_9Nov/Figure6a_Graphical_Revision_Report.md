# Figure 6(a) graphical revision — supervisor comment 1

The production plotter is `tools/reproduce_figure6a.py`. The 20 µm simulation marker and the frequency-plot legend were the only code changes.

## Outputs

- `article figures/Figure6a_Final.png` and `article figures/Figure6a.png` (600 dpi), SHA-256 `c31607bb10df8a92a92aac78d85668afa9679c229dae7717827c2a4c00906426`
- `article figures/Figure6a_Final.pdf` and `article figures/Figure6a.pdf`, SHA-256 `1d014c109248dcfe7480fb6f61a5af72a2e6a13375a959f82b52134b28a6b823`
- Manuscript copies `picture/Fig 6a.pdf` and `Definitions/picture/Fig 6a.pdf` are the same PDF.

The previous approved PNG and PDF are in `archive/figure6a_pre_analytical_marker/`. Their hashes are `feeca8d882895415316ad9a9e5a87b83e9ecdb34841d1ff7d545bb110dcfd4e5` and `cc43b7b61683cb57e2fd952528b8c590458501d7af4bff9f29a29552c316c6c0`.

## Graphical change

The simulation curve remains teal and dashed, and it still passes through every simulation frequency. Image-derived simulation points stay filled squares. The point at Δx = 20 µm, 0.329218 cycles/mm, is now an unfilled circle with the same size and dark edge. Experimental points stay gold diamonds. The legend reads `Simulation (image-derived)`, `Simulation (analytical, 20 µm)`, and `Experimental`, in the same upper-left position.

## Scientific data

`python tools/reproduce_figure6a.py` exited 0. The plotted simulation frequencies are unchanged:

`0`, `0.3292181069958847`, `0.5849663644340449`, `0.7222824124232574`, `1.005530417295123`, `2.97000297000297` cycles/mm.

The four image-derived pairs at 30, 40, 60, and 180 µm give MAE `0.052147` cycles/mm and RMSE `0.054646` cycles/mm. No frequency, threshold, phase model, or image array was edited.

The regenerated PNG has the same pixel size as the backup, 2948 by 4311. The upper 55% of the image, which contains both image rows, is identical. About 0.4% of all pixels differ, confined to the marker and legend.

## Checklist

| Check | Result |
|---|---|
| 20 µm simulation marker is unfilled | PASS |
| Other simulation markers remain filled squares | PASS |
| Experimental markers remain gold diamonds | PASS |
| Legend names the analytical point | PASS |
| Frequency values identical to the approved data | PASS |
| Four-pair MAE and RMSE unchanged | PASS |
| Upper image panels unchanged | PASS |
| No overlapping labels or clipping | PASS |
