# Customer Financial Health Analysis

Which card customers are under financial stress, what goes along with it, and can we see it one month ahead?

My part (Task 2, financial health analysis) of our team's Round 1 entry in **Business Intelligence Season 10 (BI10)**, a data competition run by ITB Club, University of Economics and Law, September 2026. The other tasks were done by the team and are not included here.

**Data:** 999 retail card customers of a consumer finance company, 10,992 customer-months in 2025. The data is **synthetic**.
**Tools:** Python (pandas, NumPy, SciPy, Matplotlib, Seaborn).

## Key findings

1. **Stress is rare and seasonal.** Only 0.86% of customer-months are stressed (score below 40), and 48% of those fall in December and January. 70 customers were stressed at least once, 52 of them for a single month.
2. **Two ratios stand out.** Spend-to-income (Spearman -0.95) and credit utilisation (-0.87) move most closely with the score. Five ratios together explain 88% of its variance, so the score is largely built from them.
3. **There is a modest early warning.** Taken alone, spend-to-income and credit utilisation each rank next month's low-health customers with an AUC of about 0.66. The current score gives 0.64.
4. **Occupation matters more than age or province.** Occupation accounts for about 27% of the variation in customers' average score, compared with 1% for age and 4% for province.
5. **67 customers (6.7%) are stressed but still highly engaged.** None of them show up when the same rule is applied to yearly averages, so monitoring has to be monthly.

![Distribution of the financial health score](figures/q1_health_distribution.png)

![Stressed but highly engaged customer-months](figures/q4_crossover.png)

## Method

| Question | Approach |
|---|---|
| How is the score distributed? | Summary statistics, health segments, monthly trend |
| What goes along with low health? | Spearman and partial correlation, OLS, Cliff's delta, single-variable AUC |
| Do groups differ? | Kruskal-Wallis test and eta squared, one row per customer, groups of 30 or more (all age bands kept) |
| Who is stressed but engaged? | Rule: health below 40 and engagement of 65 or more in the same month, checked with cutoffs from 55 to 75 |

Comparisons use ratios instead of raw VND amounts, because the synthetic amounts are not realistic.

## Limitations

- The results describe a synthetic dataset, not real customers.
- These are associations, not causes.
- The early-warning AUC rests on 73 positive cases, was measured on the same data, and has no confidence interval. The gap between 0.66 and 0.64 may be noise.
- Occupation groups come from keyword rules on job titles; 60 customers stayed unclassified.
- The score measures wellbeing. It is not a credit score and should not be used to approve or refuse credit.

## Run it

The dataset belongs to the competition organisers, so it is not included. With your own copy:

```bash
pip install -r requirements.txt
python analysis.py path/to/consumer_financial_health_engagement_2025.csv
```

All printed statistics are saved in [results.txt](results.txt), and charts in [figures/](figures).

## Author

Mai Hoàng Ngọc Hân, Applied Mathematics, University of Economics and Law, VNU-HCM
