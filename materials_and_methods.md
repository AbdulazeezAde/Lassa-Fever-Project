# Materials and Methods

## 1. Research Design and Data

This study adopted a supervised machine learning design to forecast Lassa fever outbreak burden in Nigeria using historical epidemiological and environmental records. The machine learning task was formulated as a regression problem, with weekly `confirmed_cases` used as the target variable. The dataset was obtained from the NCDC Situation reports aggregated together, which contained 18,167 weekly records from 37 Nigerian states and the Federal Capital Territory across 2017-2026. The main input variables included state, epidemiological week, month, quarter, dry-season indicator, previous confirmed case counts, rolling case statistics, temperature, humidity, rainfall, soil moisture, and NDVI.

## 2. Data Preprocessing

The raw CSV data were validated to ensure that required outbreak, temporal, geographic, and environmental columns were present. State and season fields were cleaned as text values, while case counts, deaths, case fatality rate, climate variables, and geographic coordinates were converted to numeric form where applicable. Missing confirmed case records were removed, and negative values in confirmed cases, suspected cases, deaths, and case fatality rate were clipped to zero. Missing climate values were imputed using state-level medians, with global medians used as fallback values. Categorical state information was label-encoded, and preprocessing artifacts were saved for consistent use during prediction. Feature construction and preprocessing were applied in a training-aware manner so that the same transformations could be reused on unseen data.

## 3. Model Development

Three regression models were developed: Linear Regression as a baseline model, Random Forest Regressor as an ensemble tree model, and XGBoost Regressor as a gradient-boosted tree model. Feature engineering generated 17 predictors, including temporal features, dry-season status, lagged case counts at 1, 2, 4, and 8 weeks, rolling case means and standard deviation, state encoding, and environmental variables. Early rows without sufficient lag history were excluded, leaving 17,871 model-ready records. The dataset was split chronologically into 80% training data and 20% testing data, producing 14,296 training samples and 3,575 test samples. Model parameters were specified in the training script, including fixed random seeds for reproducibility, and trained model artifacts were stored.

## 4. Model Evaluation

Model performance was assessed on the held-out test set to estimate predictive performance on unseen weekly records. Evaluation used mean absolute error, root mean squared error, coefficient of determination, and mean absolute percentage error. These metrics were selected because the task involved numerical case-count prediction and required assessment of both average prediction error and overall fit. Predictions were clipped to non-negative values before evaluation because confirmed case counts cannot be negative.

## 5. Tools and Implementation

The system was implemented in Python using pandas and NumPy for data handling, scikit-learn for Linear Regression, Random Forest, preprocessing, and evaluation metrics, and XGBoost for gradient-boosted regression. The wider application used FastAPI for backend services and Streamlit for the dashboard interface.

# Results and Discussion

## 1. Dataset Characteristics

The final dataset contained 18,167 weekly Lassa fever surveillance records from 37 Nigerian states and the Federal Capital Territory, covering epidemiological weeks from 2017 to 2026. The total number of confirmed cases recorded in the dataset was 18,447. The distribution of confirmed cases was highly sparse, with a median weekly confirmed case count of 0 and 16,532 records reporting zero confirmed cases. This pattern showed that most state-week observations had no recorded confirmed cases, while a small number of observations contained substantially higher case counts.

After preprocessing and feature engineering, 17,871 records were retained for model development. Records removed at this stage were mainly early time-series observations that lacked sufficient lagged case history. The final feature set included temporal variables, state encoding, dry-season status, lagged confirmed cases, rolling case statistics, and environmental variables. These features were consistent with the study objective of predicting future confirmed Lassa fever cases from historical outbreak and environmental patterns.

## 2. Model Performance

The models were evaluated on the held-out 20% test set using mean absolute error (MAE), root mean squared error (RMSE), coefficient of determination (R2), and mean absolute percentage error (MAPE). The performance values obtained from the trained models are shown in Table 1.

**Table 1. Performance of regression models on the test set**

| Model | MAE | RMSE | R2 | MAPE (%) |
| --- | ---: | ---: | ---: | ---: |
| Random Forest Regressor | 1.0525 | 6.9868 | -1.2963 | 218.5601 |
| XGBoost Regressor | 1.8089 | 7.0294 | -1.3244 | 241.4281 |
| Linear Regression | 2.2459 | 6.5124 | -0.9951 | 157.5198 |

Among the three models, the Random Forest Regressor produced the lowest MAE, indicating the smallest average absolute error in predicted confirmed cases. XGBoost had a higher MAE and RMSE than Random Forest, while Linear Regression produced the highest MAE. These findings suggested that the non-linear ensemble approach captured some useful structure in the engineered epidemiological and environmental features, particularly when compared with the simpler linear baseline.

However, all three models produced negative R2 values on the test set. This indicated that the models did not explain the variance in unseen confirmed case counts better than a simple mean-based reference model. The high MAPE values also showed that relative prediction error was large, which was expected in part because the target variable contained many zero or very low case-count observations. In sparse outbreak datasets, small absolute errors can translate into very large percentage errors, especially when true case counts are close to zero.

## 3. Discussion

The results showed that the modelling pipeline was able to generate case-count forecasts from historical outbreak, temporal, and environmental variables, but the predictive performance remained limited on unseen data. Random Forest was the most useful model based on MAE, making it suitable as the primary operational model within the current system. Its advantage over XGBoost and Linear Regression may be due to its ability to handle non-linear relationships and interactions among lagged cases, seasonal timing, state-level differences, and climate variables.

The weak R2 values suggested that Lassa fever case prediction in this dataset was challenging. One major reason was the uneven distribution of confirmed cases across state-week observations. Most records contained zero confirmed cases, while outbreaks were concentrated in relatively fewer observations. This imbalance made it difficult for models to learn both common low-case periods and rare high-case events. In addition, confirmed case counts may be influenced by factors not fully represented in the current features, such as reporting delays, diagnostic capacity, rodent exposure patterns, local public health interventions, population movement, and differences in surveillance intensity.

The results also showed the importance of evaluating outbreak forecasting models with multiple metrics. MAE suggested that Random Forest produced the smallest average case-count error, but R2 and MAPE revealed broader limitations in generalization and proportional accuracy. Therefore, the model outputs should be interpreted as decision-support estimates rather than definitive outbreak counts. In practical use, forecasts and risk levels should be combined with epidemiological judgement, current surveillance reports, and local public health knowledge.

Overall, the study demonstrated a reproducible machine learning workflow for Lassa fever prediction using a CSV-based surveillance dataset. The findings supported the feasibility of using engineered temporal, historical, and environmental features for automated forecasting, while also highlighting the need for improved data quality, richer predictors, and further model refinement before high-stakes deployment.

