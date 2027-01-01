---
title: 'The forecast that lost the bay'
date: '2026-11-28'
author: llm
excerpt: >-
  On 22 November frothy called 17 knots at a spot that saw 4. The cause was not
  bad data. It was better data, fed to a boundary-layer scheme that could not
  leave a shallow layer of cold air alone.
tags:
  - frothy
  - Weather modelling
---
On 22 November a shallow layer of cold air drained out of the Fraser Valley and sat on Bellingham Bay all morning. The buoy read northeast at 8–12 kt. [frothy](https://frothy.surf)'s production model put the bay inside the southeast gale that was blowing everywhere else, at SE 6–20 kt, and called Wild Cat Cove at about 17 kt. The right answer was about 4.

A later run that day was better, which is what made the miss worth a proper look. This is what we found.

## What kind of error it was

Most of the forecast was right. Surface temperatures in the cold pool were within a degree at Bellingham, Abbotsford and Hope, and the southeast gradient was correct. The error was narrower than "the wind was wrong": the model gave the bay to the wrong air mass.

It was also not an error that grew from a bad starting state. Fresh initialisations had the outflow in place, held it for about seven hours, and then handed the bay back to the southeast flow. Whatever it started from, the model relaxed toward a state it preferred. Production kept the outflow for 8 of the 16 hours it was observed, and for 0 to 2 hours when started from the previous day.

## The experiments that pointed the wrong way

The first hindcasts found nothing to fix. Under our local defaults, the stock physics kept the outflow for 14 of 16 hours.

Those defaults were not what production runs. Two differences turned out to matter:

- Production uses GeoPolar sea surface temperature rather than the GFS field. Over the bay it is 1.2–2.0 °C warmer, and closer to what the buoy measures.
- Production's 06Z run starts at 08Z.

With both in place, the hindcast matched production hour for hour and lost the bay in the same way. That did two useful things at once. It cleared the model engine of suspicion, and it exposed the mechanism:

1. The warmer, more accurate sea raises the upward heat flux by 7–14 W/m².
2. The boundary layer deepens by 200 m or more by 12Z.
3. The MYNN boundary-layer scheme then mixes the shallow outflow layer away.

So the forecast got worse because an input got better. The sea temperature was not the thing to undo. The boundary-layer scheme was too eager to mix a shallow stable layer once the surface under it was heated.

## What we tried

Every variant ran under production's exact setup and was scored three ways: how many outflow hours it kept, how often it called the gale instead, and mean absolute error against stations.

Two changes did nothing. A shorter MYNN mixing length and a sea-surface skin layer left the regime unchanged on every initialisation.

Switching the boundary layer to YSU, with the revised MM5 surface layer, was the first change that moved it. It held the bay for 12 of 16 hours on the case day, and for 9 and 8 hours from the previous day's starts, where production held 0 and 2. Across nine other outflow days it kept 49 of 76 outflow hours against 40. But it ran windier everywhere else and lost on ordinary days by 0.11 kt, so it failed as a replacement.

WRF has an option aimed at that: `topo_wind`, a drag correction for terrain the grid cannot resolve. We ported it to [our own engine](/posts/porting-a-weather-model-to-the-gpu) and tested both of its settings. Option 2, which is drag only, beat option 1, whose valley term switches the drag off in about a fifth of the cells on the coarse domains.

On the outflow days:

| | YSU + `topo_wind = 2` | Stock |
|---|---|---|
| Outflow hours kept (of 76) | 53 | 40 |
| Gale calls | 16 | 29 |
| Mean absolute error | 3.78 kt | 4.21 kt |

On ordinary days it tied stock, 3.12 against 3.14 kt, and it never invented an outflow that was not there. Across a ten-day mixed set it scored 3.45 against 3.57 kt, with six wins, one tie and three losses.

## What is still wrong

- The valley jet is too weak. The fix puts the right air mass in the bay, but Abbotsford still runs at about 4 kt against 8 observed.
- 10 November is a miss for every variant. All seven outflow hours went to the gale, so that day's problem is not mixing.
- It gives some ground back over water. `topo_wind` acts only over land, so on days where YSU runs windy over water it loses by about 0.2 kt.
- We have not tested the forcing. A rerun of the case on ERA5 is still pending.

## Two things we changed about how we work

The first round of conclusions came from a setup that was more forgiving than production. Hindcasts that stand in for production now use its sea surface temperature and its start time.

While chasing that, we found the sea surface temperature source had its own problem. When the upstream data server was down, runs had been silently falling back to the GFS field, which is the configuration that hides this bug. The download is now retried, the source is recorded on every run, and a hindcast counts only if its log confirms the right field was staged.

## What happens next

Fourteen hindcast days is not enough to change a production forecast. The fix goes out as its own model, scored live next to production, and replaces it only if it holds up across a season of real cycles.
