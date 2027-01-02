# strawberry-ca-quality

Predicting strawberry quality during controlled-atmosphere (CA) storage, and checking honestly
how good those predictions are.

[한국어 README](README.ko.md)

This started as a student logistics-competition project (2025) that predicted the decay,
firmness, vitamin C, off-flavour and colour of 'Yeobong' strawberries stored at 2 °C under
seven O2/CO2 mixes, so that a reefer container's atmosphere could be chosen for a voyage.
The original models reported R² ≈ 0.99. This repository re-evaluates them on the real
measurements, fixes several bugs, adds data from other published studies, and compares the
machine-learning models with simple shelf-life kinetics.

![Evaluation gap](docs/figures/evaluation_gap.png)

## Key findings

1. **The R² ≈ 0.99 came from the evaluation, not the model.** The 28 measured points were
   turned into 915 synthetic rows (fitted curve + tiny noise, 5 rows per day), and the rows were
   split at random. Near-copies of every test row were in the training set, so the score
   measured how well a model re-learns the fitted curves. Re-running that method reproduces the
   contest scores exactly (random forest R² 1.00, LightGBM 0.99 for firmness).
2. **Filling in an unmeasured day of a tested condition works reasonably well.** Leaving one
   real point out at a time, the best models reach R² 0.9 for firmness and vitamin C and about
   0.8 for decay (mean absolute error: firmness ≈ 4 g of 145 g, decay ≈ 3.3 percentage points,
   vitamin C ≈ 1.1 mg/100 g). A kinetic model with one or two parameters per condition is about as good as
   the best tree model (firmness MAE 3.7 g vs 4.0 g).
3. **Predicting a gas mix that was never tested is much weaker.** Leaving one whole condition
   out gives R² 0.55–0.70 at best (firmness MAE ≈ 9 g, decay ≈ 4–5 points). The air control cannot be
   predicted from the CA conditions at all, and the tree models do well on 20 % CO2 mostly
   because 3 % and 8 % O2 at 20 % CO2 behave almost the same. Interpolating kinetic parameters
   linearly in O2 and CO2 fails, because the CO2 effect is not linear: 10–15 % CO2 slows
   softening and decay throughout, while 20 % CO2 helps at first and then fails quickly after
   about two weeks (decay 33–42 % by day 24, the worst of all mixes).
4. **A model trained on one study does not transfer to another cultivar.** Trained on
   'Yeobong' at 2 °C and tested on 'Chandler' at 4 and 10 °C (Nunes et al. 2002), no model
   beats a plain "firmness falls with days" baseline, and the kinetic and tree models are worse
   than predicting the average. Cultivar and measurement method dominate.
5. **Temperature dependence follows respiration.** The Q10 of firmness loss fitted on the
   'Chandler' data (4.3) is close to the Q10 implied by published respiration rates (4.7, from
   UC Davis). With that Q10 fixed, the kinetic model predicts the held-out 4 °C data with a
   4.8-point error, against 10–11 points for LightGBM and random forest. (For held-out 10 °C the
   fitted-Q10 version did best, 4.5 points, and the respiration-Q10 version missed by 11.)
6. **An 8-day voyage cannot separate the gas mixes.** The contest planned an 8-day sailing to Singapore. On day 8 all
   six CA mixes have 0 % decay (air 3.7 %). They spread to 1.7–14.6 % by day 16 and 7.1–41.5 % by day 24. So these data
   give no reason to fine-tune the mix for a voyage on schedule; 15 % CO2 matters as cover for a delay.
7. **Shuffled measurements pass the contest's test.** With the measured values shuffled, so that gas and day say
   nothing, the random split still gives R² 0.99–1.00. Leaving out one real point gives −0.37 to −0.49 on shuffled data
   and 0.73–0.84 on the real data, so that test does tell them apart.
8. **For an unseen mix, copying a neighbour is about as good as machine learning.** Taking the value measured at the
   same CO2 and the other O2 level misses decay by 2.9 points and firmness by 7.0 g. The best models miss by 3.3 points
   and 5.4 g.

![Decay by voyage length, and the shuffled-data check](docs/figures/voyage_and_control.png)

How these were calculated, what other studies say, and what a paper would still need: [docs/voyage.md](docs/voyage.md).

## What changed from the contest code

| Issue in the contest code | Effect | Now |
|---|---|---|
| Random K-fold / 80-20 split of synthetic rows | Scores inflated to ≈ 0.99 | Leave-one-point-out and leave-one-condition-out on real points; contest method kept only for comparison |
| LightGBM monotone constraint said decay falls as CO2 rises | Contradicts the data (20 % CO2 has the most decay); contest LightGBM decay R² only 0.67 even under the leaky split | Gas effects unconstrained; only "time makes it worse" constraints kept |
| Colour a* constrained to fall over time | a* rises then falls; contest LightGBM colour R² 0.19 | Unconstrained |
| Missing off-flavour value replaced by 0 | "Not measured" became "no off-flavour" (small numeric effect here) | Left missing and skipped |
| No random seed | Every run produced different data | Seeded |
| Library defaults need 20 rows per leaf | On 28 real points this means a single leaf | Small-data settings |
| In-sample OLS R² compared with cross-validated R² | Not like for like | All models scored the same way |

The shared day-0 point (initial quality measured once and used as the start of every
condition) was kept: it is a normal experimental design, and it is stated as an assumption.

## What can and cannot be claimed

- **Supported:** at 2 °C, 10–15 % CO2 slowed softening, vitamin C loss and decay compared with
  air, and 20 % CO2 lost its advantage after about two weeks. 15 % CO2 was the best level: in
  these points 3 % O2 + 15 % CO2 had the least decay and softening, and the paper's abstract
  names 8 % O2 + 15 % CO2 as giving the longest storage life (24 days).
- **Supported, with error bars:** predicting quality on unmeasured days for the seven tested
  mixes at 2 °C ('Yeobong').
- **Not supported:** choosing an optimal mix outside the tested ones, predicting at other
  temperatures or under fluctuating reefer temperatures, or other cultivars, from this data.
  The kinetic + respiration-Q10 approach is the most promising route for temperature, but it
  needs a few measurements of the target cultivar to set its rate.

## Data

- `data/kim1998_yeobong.csv`: 28 points from Kim et al. (1998), read approximately from the
  paper, so each value is good to a few units.
- `data/literature/literature_values.csv`: 595 values from 10 published sources (tables and
  text only; nothing read off graphs), each with a URL.

Full citations, access notes and what was deliberately left out: [docs/data_sources.md](docs/data_sources.md).
The augmented (synthetic) rows are generated at run time and are never presented as data.

## Run it

```bash
pip install -r requirements.txt
python -m strawberry_ca            # full run, a few minutes; writes results/ and docs/figures/
python -m strawberry_ca --quick    # one seed, about 2 minutes
python -m strawberry_ca.voyage     # findings 6 to 8, about 4 minutes
pytest -q
```

Results: [results/summary.md](results/summary.md) (all tables), plus CSVs of every prediction.

## Repository layout

```
strawberry_ca/
  data.py       loading, shared day-0 handling, cross-study firmness pool, respiration Q10
  augment.py    the contest's curve-fit augmentation (legacy mode) and the corrected version
  models.py     mean / days-only / OLS / kinetic baselines, LightGBM, random forest, XGBoost
  evaluate.py   contest-style scores, leave-one-condition-out, leave-one-point-out, bootstrap CIs
  pooled.py     cross-study firmness retention with a Q10 kinetic model
  voyage.py     decay by voyage length, shuffled-data check, lookup baseline, fruit needed
  plots.py, cli.py
data/           measured values and literature values
docs/           data sources and figures
results/        generated tables
tests/
```

## Limitations

- 28 approximate points from one cultivar at one temperature; bootstrap intervals in
  `results/` are wide and should be read before any single number.
- The cross-study pool has two studies with different cultivars and firmness methods; only the
  ratio to day 0 is compared. Its first-order (exponential) curve cannot show the late collapse
  under 20 % CO2, so in the cross-study figure that line falls below air although the measured
  20 % CO2 fruit were firmer than air-stored fruit on day 16.
- Off-flavour is a sensory score whose scale is not documented here.
- The original contest concept also included an image model and reinforcement learning for
  choosing the atmosphere; those parts were proposals without data and are not in this repo.

## License

Code: MIT (see [LICENSE](LICENSE)). The literature values are facts taken from the cited
papers; please cite the original studies when you use them.
