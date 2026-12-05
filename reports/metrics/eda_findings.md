# EDA findings (computed)

- Working-day demand has two commuting peaks, at 8:00 (477 rentals per observed hour) and 17:00 (525); weekend demand has a single midday peak at 13:00 (380).
- Mean daily rentals: working days 4,585, weekends 4,390, holidays 3,735. The daily totals look similar because the hourly shapes differ. Registered share of daily rentals (mean of daily shares): working days 88%, weekends 71%.
- Summer has the highest mean daily demand (5,644) and Winter the lowest (2,604), -54% relative to Summer.
- Mean daily demand falls from 4,877 (clear, 463 days) to 1,803 (weather code 3, only 21 days), -63%. This is an association; temperature and season also differ across weather codes.
- Mean daily demand grew from 3,406 (2011) to 5,600 (2012), +64%; month-by-month growth ranged from +41% to +157%. This structural growth matters for both models.
- Temperature-demand Pearson r is 0.63 pooled but 0.77 within 2011 and 0.71 within 2012. This is consistent with the year-to-year growth in demand weakening the pooled estimate (not yet tested formally).
- Outliers: Tukey fences flag 0 of 731 days, but a trend-aware robust method flags 37 (34 below trend, 3 above). None was removed. Explanations available in the data: {'not explained by available variables': 12, 'adverse weather (weathersit = 3)': 11, 'within 3 days of a public holiday': 4, 'high wind (top 5% of days)': 3, 'above-trend day (not explained by available variables)': 3, 'very high humidity (top 5% of days)': 2, 'public holiday': 2}.
