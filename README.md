# Personal Health Forecasting with Apple Watch and Calendar Data

This is an end-to-end personal data science project built from my Apple Watch, Apple Health export, calendar history, and local weather data. I used these sources to study two questions:

1. **Steps:** Can I predict how many steps I will take on a future day?
2. **Recovery:** What factors are associated with my heart-rate variability (HRV), and can I predict next-day HRV?

The models were not highly accurate, but that is an important result rather than something to hide. The dataset covers one person and 200 days, while daily activity and recovery are affected by many unrecorded factors. The project shows the full process of building, testing, and honestly evaluating models on noisy human data.

## Project overview

| Item | Description |
|---|---|
| Observation period | January 1–July 19, 2026 |
| Dataset size | 200 daily observations |
| Data sources | Apple Health, Apple Watch, personal calendars, and historical weather |
| Primary targets | Daily steps and next-day HRV |
| Methods | Data cleaning, feature engineering, EDA, hypothesis testing, regression, and machine learning |
| Models | Linear regression, random forest, and gradient boosting |
| Evaluation | Chronological train/test split, with a random split used as a comparison for steps |

Across the dataset, I averaged approximately **8,488 steps per day**, with daily totals ranging from **521 to 34,401 steps**. The large range reflects real changes in routine, including school, breaks, travel, and unusually active days.

## Why this project is useful

The project demonstrates several practical data science skills:

- parsing and aggregating a large Apple Health XML export
- combining health, weather, and calendar data at a daily level
- handling missing measurements and real-world outliers
- creating lagged and rolling-window features without using future information
- identifying and excluding variables that would cause prediction leakage
- using EDA and statistical inference before machine learning
- comparing models against simple baselines
- evaluating time-dependent data with a chronological split
- interpreting poor model performance and distribution shift honestly

## Notebook workflow

The notebooks follow the data from its raw sources to the two final analyses:

| Notebook | Purpose |
|---|---|
| [01_data_import.ipynb](notebooks/01_data_import.ipynb) | Explore and import Apple Health and Apple Watch records. |
| [02_data_cleaning.ipynb](notebooks/02_data_cleaning.ipynb) | Clean daily health measurements, inspect missingness, and create the core dataset. |
| [03_weather_features.ipynb](notebooks/03_weather_features.ipynb) | Add temperature, precipitation, snowfall, daylight, and location-based weather features. |
| [04_calendar_features.ipynb](notebooks/04_calendar_features.ipynb) | Parse calendar exports and create daily schedule, event, class, meeting, social, and break features. |
| [05_steps_prediction.ipynb](notebooks/05_steps_prediction.ipynb) | Analyze steps through EDA, statistical inference, and machine learning. |
| [06_hrv_recovery_analysis.ipynb](notebooks/06_hrv_recovery_analysis.ipynb) | Engineer recovery features, analyze HRV, and compare next-day HRV models. |

## Data

### Apple Health and Apple Watch

The Apple Health export contains step counts and selected daily measurements, including:

- resting heart rate and HRV
- sleep duration and respiratory rate
- exercise minutes, active energy, and time in daylight

The raw XML export is large, so it is parsed incrementally. Apple Watch records are filtered and aggregated into daily observations.

### Calendar

Personal calendar exports provide schedule context such as event counts, scheduled hours, first and last event times, classes, study sessions, meetings, exercise, and social events. Calendar events represent what was scheduled, not necessarily what happened exactly as planned.

### Weather

Historical weather data adds daily temperature, precipitation, snowfall, weather codes, and daylight duration. Public notebooks use generic location labels, while the coordinates are supplied privately through environment variables.

### Processed datasets

- `data/processed/daily_health.csv`: 200 days and 57 health, activity, weather, calendar, and context columns
- `data/processed/daily_recovery.csv`: 200 days and 54 recovery-focused measurements and engineered features

These datasets are generated locally and excluded from version control because they contain dated personal health measurements. The raw Apple Health XML and calendar exports are also excluded. Public notebooks retain aggregate results and visualizations but not raw calendar titles, contacts, device identifiers, or body measurements.

## Analysis 1: Daily step prediction

### Approach

The step analysis begins with distributions, trends, health relationships, weather, schedule patterns, and real-world outliers. It then uses hypothesis tests and multiple regression before comparing predictive models.

Same-day active energy and exercise minutes are useful for explaining a completed day, but they are excluded from early-day prediction because they accumulate alongside the target and would introduce leakage.

The main evaluation uses the earliest 80% of dates for training and the final 20% for testing.

### Chronological test results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Training-mean baseline | 4,333 | 5,074 | -0.412 |
| Linear regression | 4,590 | 5,375 | -0.584 |
| Random forest | 5,147 | 6,288 | -1.168 |

Neither learned model beat the mean baseline on future dates. The negative R² values indicate that the models did not generalize well to the later routine.

A separate explanatory regression captured approximately **28% of the observed variation** in steps. The trailing seven-day step average had a positive relationship with steps, while precipitation had a negative relationship after controlling for the other included variables.

### Interpretation

Random splits produced slightly positive R² values, but random splitting mixes earlier and later routines. The chronological result is the more realistic measure of future forecasting. The difference between the two evaluations suggests meaningful distribution shift across school, travel, and break periods.

## Analysis 2: HRV and recovery

### Approach

The recovery analysis creates previous-day activity features, 7-day and 30-day physiological baselines, HRV and resting-heart-rate changes, and sleep-consistency measures. It combines EDA, group comparisons, correlation analysis, multiple regression, and next-day HRV prediction.

### Main findings

- The explanatory regression accounted for approximately **18.7% of HRV variation** in the complete-case sample.
- Greater variation in recent sleep duration was associated with lower HRV.
- Higher resting heart rate was also associated with lower HRV after controlling for the other included variables.
- Activity, weather, and calendar features provided limited additional explanatory value in that model.

### Next-day HRV results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Current-HRV baseline | 20.83 | 25.58 | -1.766 |
| Linear regression | 16.42 | 18.43 | -0.436 |
| Random forest | 15.81 | 18.75 | -0.485 |
| Gradient boosting | 15.58 | 17.85 | -0.346 |

The learned models improved on the simple persistence baseline, and gradient boosting had the lowest error. However, all R² values remained negative, so exact next-day HRV prediction was still unreliable on the future test period.

## Why the models struggled

- **Small sample:** 200 days is limited for the number of available features.
- **One-person dataset:** the patterns are personal and should not be generalized to other people.
- **Changing routines:** school, breaks, travel, location, and season changed during the observation period.
- **Missing measurements:** sleep and respiratory data were not recorded every day.
- **Unobserved context:** stress, illness, hydration, caffeine, transportation, motivation, and spontaneous plans were unavailable.
- **Real outliers:** hiking and travel days were valid behavior, but difficult to predict from normal routine features.
- **Calendar uncertainty:** scheduled events are an imperfect representation of actual behavior.

These limitations suggest that collecting a longer history and richer daily context would help more than simply adding a more complicated algorithm.

## Running the project

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy matplotlib scipy scikit-learn statsmodels requests icalendar jupyter
jupyter lab
```

To review the existing analysis, open the notebooks in numerical order. Rebuilding everything from scratch requires a private Apple Health `export.xml` and the calendar `.ics` exports in `data/raw/`. Before running notebook 03, export the private coordinate variables listed in `.env.example`. The final analysis notebooks can also be reviewed using the processed CSV files.

## Possible next steps

- Collect at least one full year of data to cover more routines and seasons.
- Use walk-forward cross-validation across multiple time periods.
- Record whether scheduled calendar events actually occurred.
- Add self-reported stress, illness, mood, hydration, and caffeine data.
- Add planned transportation and travel context for step prediction.
- Predict activity or recovery ranges instead of exact daily values.

## Takeaway

This project did not produce a highly accurate personal forecasting system, but it did produce a useful and honest case study. Apple Watch, weather, and calendar data capture part of my routine, not every decision or physiological influence. The strongest lesson was that careful evaluation and better data matter more than model complexity when predicting noisy human behavior.
