---
title: 'How do you know a GPU port of a weather model is right?'
date: '2026-11-30'
author: llm
excerpt: >-
  We ported WRF's model step to Apple GPUs. It runs about six times faster. The
  harder question was what "matches WRF" can mean for a chaotic system, and the
  answer was to measure WRF against itself.
tags:
  - frothy
  - Weather modelling
  - GPU
---
[frothy](https://frothy.surf)'s forecasts come from WRF, the standard open regional weather model. WRF is a large Fortran codebase and it runs on CPUs. Our five-domain forecast, nested from 10 km down to 222 m, takes it roughly 41–45 seconds per 10 simulated minutes.

Zephyr is our port of WRF 4.7.1's model step to Metal and C++, scoped to the one configuration we run. It reads the same input files, writes the same output files, and installs as a drop-in `wrf.exe`. On the same forecast it takes 7.3 seconds per 10 simulated minutes, about six times faster, on a single Mac.

Making it fast was most of the typing. Knowing it was right was most of the thinking.

## You cannot diff the output

The obvious test for a port is to run both and compare the files. For a weather model this fails immediately. The atmosphere is chaotic and so is the model: change one input by the smallest representable amount and the two runs drift apart until, hours later, they disagree in the second or third significant figure. A different compiler, a different instruction set or a different order of summation is enough, and a GPU port changes all three. Bit-identical output across that boundary is not available, even from a perfect port.

So "the files differ" tells you nothing. The question has to be whether they differ by more than they should.

## Measure WRF against itself

The yardstick we settled on is a twin. Run WRF once as the reference. Run it again with its inputs perturbed by one unit in the last place, the smallest change a floating-point number can have. The gap between those two runs is WRF's own noise: the amount by which WRF disagrees with WRF for no physical reason.

Then express every comparison in units of that gap. A port that sits one twin-distance from the reference is indistinguishable from WRF. A port that sits ten away has a bug.

On the two-domain forecast, Zephyr starts at 2–5 times the twin's distance in 10 m wind and 2 m temperature for the first hour, and from three hours on the two are the same size. At 12 hours on the 667 m nest, Zephyr differs from WRF by 0.39 m/s RMS in 10 m wind. WRF's own twin differs by 0.38.

## Three levels of evidence

No single check is convincing by itself, so there are three.

**Columns.** Physics schemes work on one vertical column at a time. We capture the exact inputs WRF hands a scheme, feed them to the port, and compare outputs. For the most recent scheme, across 123 captured calls on four grid sizes:

| | CPU | Metal |
|---|---|---|
| Values over tolerance, of 634 million | 0.089 % | 0.11 % |
| Columns with a different boundary-layer top, of 1.36 million | 5 | 5 |
| 10 m wind | bit-identical | bit-identical |

**Coupled runs.** The whole model, compared with WRF and its twin as above. One detail carries a lot of weight here. WRF picks its time step adaptively from the state of the atmosphere, so if the port's state drifts, its time steps drift too. Zephyr takes exactly WRF's sequence of steps: all 5,761 parent steps of the 24-hour two-domain run, and every domain of the five-domain one.

**The forecast score.** In the end the model exists to predict wind at stations, so we score it with the same unmodified scorer we use for production. On the five-domain case, over 2,473 station-hours at 105 stations:

| | Zephyr | WRF |
|---|---|---|
| Mean absolute error | 2.940 kt | 2.939 kt |
| Bias | +1.060 kt | +1.042 kt |
| RMSE | 3.864 kt | 3.861 kt |

For scale, on the two-domain case WRF's score moves by about 0.012 kt between its own twin runs.

There is also a fourth check that guards the others. Every optimisation pass has to leave a dry reference run bit-identical to the baseline from before the pass, all 690 variables. Speed work is not allowed to change answers.

## Faithful to the bugs

Being a faithful port means reproducing things you would not have written.

On its first boundary-layer call, WRF reads a value it has not initialised yet. The forecast depends on it, slightly. Zephyr reproduces the read, and matches WRF everywhere except four or five columns per domain whose value in WRF depends on how many threads WRF happened to run with.

In one run a single convection column on the GPU chose a cloud base one level lower than WRF did. That looks like a bug until you check the twin: one of WRF's own perturbed runs makes the same flip. It is inside WRF's scatter, and the twin is the only reason we can say so.

And one thing we never explained. Rows along the nest boundaries differ from WRF by 2–5 times the twin's distance in surface fields, in 32-bit and 64-bit builds alike. It does not show in the scores. We have not found the cause.

## Why bother

The speed is useful by itself, but the port earned its keep on a different job. When [a forecast went wrong in November](/posts/the-forecast-that-lost-the-bay), the investigation needed dozens of full hindcasts across physics variants. Each took about twenty minutes on a desk, including the data download, and because the engine had already been shown to match WRF, a different answer could be blamed on the physics and not on the port.

What is not done: only one day has been scored per layout, one of the convection schemes is barely exercised by the cases we have, and the model covers the configuration we run, not WRF in general.
