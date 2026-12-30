# Data sources

All numbers in `data/` were read from published papers. Nothing was simulated except the
augmented rows that `strawberry_ca.augment` generates at run time (they are never saved as data).

## `data/kim1998_yeobong.csv` (used for the main evaluation)

Kim, J.-G., Hong, S.-S., Jeong, S.-T., Kim, Y.-B. & Jang, H.-S. (1998). CA저장조건에 따른 '여봉'
딸기의 품질변화 [Quality changes of 'Yeobong' strawberry with CA storage conditions].
*Korean Journal of Food Science and Technology* 30(4): 871–876.
Abstract: https://koreascience.kr/article/JAKO199803042077973.page

- 'Yeobong' strawberries at 2 °C; air control and O2 3 or 8 % × CO2 10, 15 or 20 %.
- 28 points: day 0 (initial) and 3–4 sampling days per condition up to day 28.
- Decay (%), firmness (g), vitamin C (mg/100 g), off-flavour (sensory score), peel colour a*,
  and juice ethanol (ppm) on day 24 for the CA conditions.
- **Precision:** the values were read approximately (most likely from the paper's figures);
  the working sheet marked them with "~". Treat them as ± a few units.
- **Missing:** off-flavour for the air control on day 16 was not available and is left empty.
- **Assumption:** day 0 is the initial quality measured once before storage and is used as the
  starting point of every condition.
- The abstract states that 8 % O2 + 15 % CO2 gave about 24 days of storage life, 4–8 days longer
  than the other CA treatments and 12 days longer than air, and that 20 % CO2 was unacceptable
  by day 20.

## `data/literature/literature_values.csv` (595 values from 10 sources)

Columns: `study_key, cultivar, temperature_c, o2_pct, co2_pct, storage_day, metric, value, unit,
source_type, location_in_paper, url`. `source_type` is `table`, `text` or `abstract`; no value
was read from a graph. Air is written as 21 / 0. Values were read through a text conversion of
each page; two tables were read twice and matched, but spot-check against the original before
relying on a single value. Rows that looked odd are flagged in `location_in_paper`.

| Key | Study | What it adds | Access |
|---|---|---|---|
| `Nunes2002_Chandler` | Nunes, Morais, Brecht & Sargent (2002). Fruit maturity and storage temperature influence response of strawberries to controlled atmospheres. *J. Amer. Soc. Hort. Sci.* 127(5): 836–842. | 'Chandler', 4 and 10 °C, air vs 5 % O2 + 15 % CO2, two maturities, 1–2 weeks (± 1 day at 20 °C): firmness, colour, SSC, acidity, anthocyanin, decay (text). **Used in the cross-study test.** | Open (CC BY-NC 4.0 per the UCP repository) |
| `Li1989_Selva_*` | Li & Kader (1989). Residual effects of controlled atmospheres on postharvest physiology and quality of strawberries. *J. Amer. Soc. Hort. Sci.* 114(4): 629–634. | 'Selva', 2 °C, nine low-O2 / high-CO2 atmospheres for 7 d then 7 d air: ethanol, firmness, flesh colour. | Free to read (ASHS) |
| `Pelayo2003_*` | Pelayo, Ebeler & Kader (2003). Postharvest life and flavor quality of three strawberry cultivars kept at 5 °C in air or air + 20 kPa CO2. *Postharvest Biol. Technol.* 27: 171–183. | 3 cultivars, 5 °C, air vs +20 kPa CO2, up to 13 d: colour, SSC, acidity. | UC-hosted copy |
| `Eum2021_Seolhyang_*` | Eum, Han & Lee (2021). High-CO2 treatment prolongs the postharvest shelf life of strawberry fruits by reducing decay and cell wall degradation. *Foods* 10(7): 1649. doi:10.3390/foods10071649 | 'Seolhyang', 3 h 30 % CO2 at 20 °C then 10 °C air, days 0–14: peel colour (Table 1). Firmness and respiration are figure-only and not included. | CC BY 4.0 |
| `Park2020_Maehyang_*` | Park, Kim & Hwang (2020). *Protected Horticulture and Plant Factory* 29(2): 153–160. doi:10.12791/KSBEC.2020.29.2.153 | 'Maehyang', 4/8/10 °C, no precooling rows: firmness (unit not stated), SSC, Hunter colour. | KoreaScience |
| `Park2010_*` | Park & Hwang (2010). *J. Bio-Environment Control* 19(4): 366–371. | 'Maehyang', 'Soogyeong', 4/8/10 °C: Hunter colour (some values flagged as implausible). | KoreaScience |
| `Kim2016_Seolhyang_*` | Kim, Choi & Park (2016). *Korean J. Food Preservation* 23(1): 12–19. doi:10.11002/kjfp.2016.23.1.12 | 'Seolhyang', CO2 pretreatment: a few values from the text (the paper is internally inconsistent on some settings). | KoreaScience |
| `Nunes1995PBT_*` | Nunes, Brecht, Morais & Sargent (1995). *Postharvest Biol. Technol.* 6: 17–28. | 3 cultivars, 7 d at 1 °C + 1 d at 20 °C, no cooling delay. | Open copy (UCP repository) |
| `Li2022_Arabella` | Li et al. (2022). *Front. Plant Sci.* 13: 842317. doi:10.3389/fpls.2022.842317 | Spoilage percentages stated in the text. | CC BY |
| `UCDavis_ProduceFacts` | Mitcham, Crisosto & Kader. Strawberry: Recommendations for Maintaining Postharvest Quality. UC Davis Postharvest Center. | Respiration 6–10 (0 °C), 25–50 (10 °C), 50–100 (20 °C) mL CO2/kg·h. **Used for the Q10 prior.** | Public web page |

## What was left out, and why

- **Nunes et al. (1995), Proc. Fla. State Hort. Soc. 108: 273–278** ('Chandler', CA at 4 and
  10 °C, four harvests). A 16-row summary of this study existed in the original contest
  material, but the paper is restricted-access and the values could not be checked, so they are
  not included.
- **Firmness and respiration for 'Seolhyang' (Eum et al., 2021).** They are shown only in a
  figure; values read off the figure by eye are not included.
- Studies whose data are only in figures (e.g. Eum et al. 2025, Min et al. 2020, Alamar et al.
  2017) are not included. Digitising those figures is a sensible next step; such values should
  be marked `figure`.
