# Gull & Grind Sales Dashboard

## What the app does

Explore five Niagara cafés using the [course data](https://github.com/Brainologist/Python-For-Data-Analytics/tree/main/Data). The typical-weather plan totals **CAD 3,871,200.11** in 2026. A summer 2°C warmer raises the estimate to CAD 3,992,267.48, holding other inputs fixed.

From the repository root in Codespaces run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the forwarded port. To rebuild the submitted baseline, run `python model.py`. Moving the slider leaves the CSV unchanged.

## How to use each page

Select one or more stores. History starts with 2025 selected. Change dates to compare other periods.

- **Overview** shows locations and four measures against the prior year. Select one shop for its own results. Niagara Falls has no records before May 17, 2024.
- **Trends** compares totals by day, Monday-based week or month. Select transactions or a sales category.
- **Patterns** compares open-day averages by weekday, month, holiday, festival or Brock session. Rare events have small samples.
- **Weather** plots daily highs against demand and compares days with precipitation to dry days. Snow counts as precipitation.
- **Efficiency** tracks spending and staffing ratios. Choose a weekday to compare promotion and ordinary sales. This comparison alone cannot establish profitability.
- **2026 forecast** compares 2025 actuals with 2026 projections for the selected stores. Choose monthly or weekly totals and adjust summer highs. Week 1 runs from January 1 through the first Sunday. The table separates shops.
- **About the data** counts closures and gaps for the selected stores across all years.

## Forecast method and model fit

Each shop has a separate ridge regression for log(1 + sales). It uses month, weekday, holiday, event, university session, promotion, year, precipitation occurrence and temperature. Above 15°C the temperature effect can change and differ on weekends. A penalty of one limits extreme estimates for rare events. The average exponentiated residual corrects for converting predictions back to dollars.

| Shop | Training years | Historical R² |
|---|---|---:|
| Downtown | 2025 | 0.819 |
| Port Dalhousie | 2022–25 | 0.941 |
| Niagara-on-the-Lake | 2022–25 | 0.934 |
| Brock | 2022–25 | 0.922 |
| Niagara Falls | 2025 | 0.955 |

The models explain about 82–95% of variation in daily sales on training days. These figures do not measure future weekly error. Downtown traffic fell in 2025 and Niagara Falls had a partial opening year, so both use only 2025 and flat underlying traffic. Elsewhere the model carries forward half the percentage change in average open-day customers from 2024 to 2025, capped at ±5%.

Weather uses regional daily observations from 2022–25 averaged across a centered 29-day calendar window. The baseline uses precipitation frequency and typical highs. The slider shifts June through August highs only. Year indicators hold the baseline at 2025 prices. The traffic adjustment uses customer counts, so the April 1 price increase enters only once as a 1.03 multiplier. The model assumes no additional customer response to that increase.

## Closed days and missing values

Of 6,438 store-days, 1,111 were closed. Their zeros remain in totals but never enter open-day averages or model fitting. Planned closures receive zero. There are 30 missing temperature entries and eight missing entries each for customers, coffee, ice cream, food and total sales. Blank holidays and events mean none. Summaries omit missing measurements, so totals may understate activity. Ratios use complete pairs with positive denominators. Training excludes missing sales or weather. Weather averages use available observations.

## AI-use statement

I used OpenAI ChatGPT (Codex, GPT-6) to interpret the brief, retrieve the course data, write the dashboard and regression code, generate the forecast, run local tests and draft this README.
