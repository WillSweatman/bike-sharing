# bike-sharing

The aim of this project is to test out some machine learning concepts on a well-known dataset - Bike Sharing [[1]](#ref-bike-sharing).

## Initial Data Plots

The initial exploration focuses on plotting the raw dataset to understand the overall shape of the data and feature relationships before modeling.

- Notebook: `plot_raw_data.ipynb`
- Data sources: `data/day.csv` and `data/hour.csv`
- Goal: visually inspect distributions and trends in bike rental counts and key weather/time variables.

## Linear Regression

This branch adds a first baseline regression model for the daily dataset:

- Notebook: `linear_regression_daily_temp.ipynb`
- Model: linear regression of `cnt` against `temp`
- Reusable equation artifact: `artifacts/daily_cnt_temp_equation.json`

The saved artifact contains the fitted intercept, slope, and basic fit metrics (`r2`, `rmse`) so predictions can be reproduced in other scripts or notebooks.

## References

[1] <a id="ref-bike-sharing"></a>H. Fanaee-T, [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, 2013.