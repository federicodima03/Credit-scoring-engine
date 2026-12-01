# Pricing Sovereign Default Risk in the Euro Area

**A comparative CDS analysis of France, Italy and Germany (2020–2026)**

How did financial markets price sovereign credit risk in France and Italy between March 2020 and November 2026? This study uses Germany as a benchmark and examines how the level and maturity profile of sovereign credit default swap (CDS) spreads changed over time, including the repricing that put French five-year spreads above Italy's in autumn 2026.

## Data and methods

- **CDS quotes.** The paper uses USD-denominated sovereign CDS quotes from Bloomberg for France and Germany and Investing.com for Italy. All three countries are compared at 1, 2, 3, 5, 7 and 10 years. The Italian dataset also includes 20- and 30-year maturities. The paper describes how repeated Bloomberg quotes and selected anomalous Italian observations were screened.
- **Implied default risk.** The credit triangle provides a flat-hazard estimate for each maturity. A piecewise-constant hazard rate is then bootstrapped from the CDS term structure to compare near-term and longer-term credit risk. The base case assumes 40% recovery.
- **CDS returns and cross-market comparisons.** The study uses risky DV01 to approximate mark-to-market CDS returns and compares weekly credit moves with national equity indices and government bond spreads over the German Bund.
- **Event study.** The study measures changes in five-year CDS spreads around selected ECB, political and rating events against a baseline estimated from the 110 trading sessions ending 11 sessions before each event.

## Selected findings

On **29 October 2026**, France had the widest five-year CDS spread of the three countries. Under the credit triangle and a 40% recovery assumption, the paper reports:

| Country | 5-year CDS spread | Implied 5-year default probability |
| --- | ---: | ---: |
| France | 92 bp | 7.40% |
| Italy | 69 bp | 5.60% |
| Germany | 12 bp | 1.03% |

The estimated French hazard rate rose from **0.77% per year in the first year** to **3.16% per year between years 7 and 10**. After the French National Assembly was dissolved in June 2024, France's five-year CDS spread widened by about **15 bp over the following week**.

The probabilities are **risk-neutral** estimates. They depend on the assumed recovery and reflect risk and liquidity premia. The event study describes the timing and size of market moves. Anticipation, overlapping announcements and dependence in daily spread changes limit causal interpretation.

## Code and reproducibility

The figures above are results reported in the paper. The standalone `01_prepare_france.py` script covers the initial preparation of French CDS data. It reshapes the six French series into a single table and flags runs of unchanged quotes for review. The script retains flagged observations. The paper applies additional cleaning rules and uses data for all three countries.

The French script uses Python's standard library. To run it, use a local ZIP archive with six CSV files named `FRANCE_CDS_<tenor>Y_USD_*.csv`. Each CSV needs a `Data` column (DD.MM.YYYY) and an `Ultimo` column (spread in basis points).

```bash
python3 01_prepare_france.py --input /path/to/France_CDS.zip --output data/processed
```

The script generates `france_cds_long.csv` and `france_cds_quality_summary.csv`. The source market quotes are obtained separately from the data providers.

## Authors

Leonardo Satoru Alosi, Giordana Abbondanza and Federico Di Marcantonio.

Starting Finance Club Sapienza · Econometrics for Financial Markets, Sapienza University of Rome · Supervised by Prof. Stefano S. Galiani · November 2026.
