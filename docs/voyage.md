# What the data support for a real voyage

Written for findings 6 to 8 of the README. Run `python -m strawberry_ca.voyage` to repeat them.

## Decay on arrival

Measured decay (%) of 'Yeobong' at 2 °C, read from Kim et al. (1998). Blank: not measured.

| Day | Air | 3/10 | 3/15 | 3/20 | 8/10 | 8/15 | 8/20 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3.7 | 0 | 0 | 0 | 0 | 0 | 0 |
| 16 | 19.9 | 9.5 | 1.7 | 14.6 | 4.4 | 7.7 | 13.9 |
| 24 | | 14.9 | 7.1 | 41.5 | 14.6 | 12.8 | 32.7 |

Columns are O2 % / CO2 %. The day each mix reaches 10 % decay, by a straight line between measured days: air 11.1,
3/20 13.5, 8/20 13.8, 3/10 16.7, 8/15 19.6, 8/10 20.4, 3/15 26.5.

The paper itself names 8/15 as the best mix, not 3/15, because it weighs off-flavour and ethanol as well as decay. The
best mix therefore depends on which quality limit comes first.

"0 %" is not proof of no decay. The number of fruit per sample is not recorded here. With 30 fruit and none decayed,
the true share could still be 9.5 %; with 100 fruit, 3.0 % (95 % upper limits).

## The shuffled-data check

1. Shuffle the 27 measured rows after day 0 among themselves, so gas and day carry no information.
2. Build the contest's synthetic daily rows from fitted curves and split them at random into five folds.
3. Repeat 20 times with a random forest. Tables: `results/negative_control.csv`.

| R², median of 20 | Decay | Firmness | Vitamin C |
|---|---:|---:|---:|
| Shuffled, random split of synthetic rows | 1.00 | 0.99 | 1.00 |
| Shuffled, one real point left out | −0.49 | −0.37 | −0.40 |
| Real data, one real point left out | 0.74 | 0.84 | 0.73 |

This kind of leakage is common in science that uses machine learning
([Kapoor and Narayanan 2023](https://doi.org/10.1016/j.patter.2023.100804)).

## What other studies say

- [Choi et al. 2016](https://doi.org/10.4236/as.2016.712074) shipped 'Maehyang' by sea for 10 days at 1 °C and saw no
  decay below 4 °C for up to 15 days, with or without a CO2 treatment. It appeared after two days at room temperature.
- [Eum et al. 2025](https://doi.org/10.3390/foods14172959) kept 'Geumsil' for 7 days at 4 °C in 5 % O2 + 12 % CO2 or in an
  ordinary reefer. Decay and softening were lower after CA during the following days at 10 °C. So on a short voyage the
  gain shows after arrival, which the 1998 data cannot show because fruit were not moved to a warmer place.
- [El-Kazzaz et al. 1983](https://doi.org/10.1094/Phyto-73-282) let rot spread from infected fruit for 21 days at 3.3 °C (a nesting test).
  Rotted berries out of 20: air 19.3, air + 15 % CO2 0.15, 2.3 % O2 + 5 % CO2 14.0. The CO2 level did more than low O2.

These papers were read through an automatic summary of their text. Check numbers in the originals before citing them.

## What a paper would still need

- **The original values.** The 28 points were read approximately. Check them against the paper, and record its replicates
  and fruit per sample.
- **Replicates.** One value per condition and day gives no error within a condition. Telling 1.7 % from 7.7 % decay takes
  about 195 fruit per treatment (80 % power, two-sided 5 %), and 7.1 % from 12.8 % about 430.
- **A warm period after arrival**, such as 3 to 7 days at 10 °C, because that is where the gain of a short voyage shows.
- **More than one cultivar and temperature**, measured the same way.
