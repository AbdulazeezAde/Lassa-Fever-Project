# Lassa Project Data and Prediction Flow

## Data Ingestion

The project starts by reading one main CSV file: `datasets/raw/lassa_fever_data.csv`.

This file contains weekly Lassa fever records for Nigerian states. It includes the year, week, state, confirmed cases, suspected cases, deaths, weather values, season, and past case counts.

When the file is loaded, the system checks that the important columns are present. It also cleans the values so case numbers are not negative, empty state names are removed, and the rows are arranged by year, week, and state.

The dashboard can also upload a new CSV file. When a new file is uploaded, the system checks it first before replacing the active data file.

## Feature Engineering

Feature engineering means preparing the data in a way that helps the model understand patterns.

In this project, the system looks at simple clues such as:

- the state
- the week of the year
- the month and quarter
- whether the week is in the dry season
- recent confirmed cases from earlier weeks
- average cases over recent weeks
- weather and environment values like temperature, humidity, rainfall, soil moisture, and NDVI

These clues help the model learn how Lassa fever cases change over time and across states.

## Training

Training is done offline using the active CSV file.

The system is trained to predict `confirmed_cases`. This means the main model task is a **regression problem**, not a classification problem.

A regression problem predicts a number. In this project, that number is the expected number of confirmed Lassa fever cases.

A classification problem would predict a category, such as `Low Risk` or `High Risk`. This project does create risk categories later, but those categories are created from the predicted case numbers. The models themselves are trained to predict case counts.

During training, the system uses the cleaned data and the prepared clues to teach the models how past conditions relate to confirmed Lassa fever cases. It learns from examples like:

- which state the record belongs to
- which week and season it is
- how many cases happened in recent weeks
- the recent average number of cases
- weather and environment values for that period

The data is split into two parts. The first part is used to teach the models. The second part is kept aside to check how close the predictions are to the real case numbers.

The project trains three models:

- Random Forest
- XGBoost
- Linear Regression

Random Forest and XGBoost are stronger models that can learn more complex patterns. Linear Regression is a simpler model that acts as a baseline for comparison.

After training, the saved model files are stored in `datasets/models/`. The project also saves a simple performance record so the team can compare how close each model came to the real case numbers.

## Prediction

Prediction uses the saved model files and the latest rows from the CSV data.

The system starts from the most recent case history for each state and then predicts future confirmed cases. It can produce forecasts for short periods such as 1 week, 4 weeks, and 12 weeks.

For each prediction, the system also gives a risk level:

- Low
- Moderate
- High
- Critical

These risk levels are not the main training target. They are created after prediction by looking at the predicted number of cases.

The dashboard and API use these predictions to show national forecasts, state forecasts, and state risk levels.

In simple terms, the project works like this:

1. Read the Lassa fever CSV file.
2. Clean and check the data.
3. Create useful clues from dates, seasons, past cases, and weather.
4. Train models using old records.
5. Use the saved models to predict future cases and risk levels.

