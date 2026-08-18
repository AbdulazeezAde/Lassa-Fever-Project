# Results and Discussion

## 1. Dataset Characteristics

The original dataset contained 18,167 validated weekly Lassa fever surveillance records from 37 Nigerian states and the Federal Capital Territory, covering epidemiological weeks from 2017 to 2026. The target variable for model training was confirmed_cases, while the main input variables included temporal indicators, state encoding, lagged confirmed cases, rolling case statistics, and environmental variables.

The original dataset was highly sparse. Many state-week records represented periods with no recorded outbreak activity, which affected model learning and evaluation. To test whether a more consistent outbreak-focused dataset would improve model performance, a second training run was performed after removing only records where all four outbreak indicators were zero at the same time: confirmed_cases, suspected_cases, deaths, and cfr. This filtering rule removed 16,346 fully empty records and retained 1,821 records with at least one outbreak-related value present. After lag-based feature engineering, 1,565 model-ready records remained, of which 1,252 were used for training and 313 were used for testing.

## 2. Original Model Performance

The first training run used the original dataset without removing fully empty outbreak records. After preprocessing and feature engineering, 17,871 model-ready records were produced and split chronologically into 14,296 training samples and 3,575 test samples. Table 1 presents the performance of the original models.

**Table 1. Original model performance using all model-ready records**

| Model | MAE | RMSE | R2 | MAPE (%) |
| --- | ---: | ---: | ---: | ---: |
| Random Forest Regressor | 1.0525 | 6.9868 | -1.2963 | 218.5601 |
| XGBoost Regressor | 1.8089 | 7.0294 | -1.3244 | 241.4281 |
| Linear Regression | 2.2459 | 6.5124 | -0.9951 | 157.5198 |

In the original run, Random Forest produced the lowest MAE, indicating the smallest average absolute error. However, all three models produced negative R2 values, showing that the models did not explain the variance in unseen confirmed case counts better than a simple mean-based reference model. This weak generalization was likely influenced by the large number of zero-outbreak records in the dataset.

## 3. Filtered Dataset Model Performance

The second training run used only records where at least one of the four outbreak indicators had a non-zero value. This produced a more outbreak-focused dataset for model comparison. Table 2 shows the metrics obtained from this filtered training run.

**Table 2. Model performance after removing records where confirmed cases, suspected cases, deaths, and CFR were all zero**

| Model | MAE | RMSE | R2 | MAPE (%) |
| --- | ---: | ---: | ---: | ---: |
| Random Forest Regressor | 9.0577 | 14.9976 | 0.0901 | 302.0191 |
| XGBoost Regressor | 8.1260 | 12.9643 | 0.3201 | 258.0846 |
| Linear Regression | 14.3978 | 28.9012 | -2.3789 | 547.9983 |

In the filtered run, XGBoost achieved the best overall performance, with the lowest MAE and RMSE and the highest R2 value. Its R2 score of 0.3201 showed that the model explained a meaningful proportion of the variance in the filtered test set. Random Forest also improved from a negative R2 in the original run to a positive R2 of 0.0901, although its error values were higher than those of XGBoost. Linear Regression performed poorly on the filtered dataset, with a strongly negative R2 and the highest error values.

## 4. Comparison of Original and Filtered Results

Filtering the dataset changed the interpretation of model performance. In the original run, Random Forest appeared strongest by MAE, but all models had negative R2 values. After removing fully empty outbreak records, XGBoost became the best-performing model across MAE, RMSE, and R2. This suggests that the original dataset contained many non-informative zero records that reduced the ability of non-linear models to learn meaningful outbreak patterns.

The filtered run improved the R2 scores for the tree-based models. Random Forest improved from -1.2963 to 0.0901, while XGBoost improved from -1.3244 to 0.3201. This was an important improvement because R2 changed from poor explanatory performance to positive explanatory performance. However, the absolute error values increased after filtering. This increase was expected because the filtered dataset contained more active outbreak records and fewer easy zero-case records, making the prediction task more difficult in terms of case-count magnitude.

MAPE remained high in both experiments. This indicates that percentage-based error was unstable for this problem, especially because many true confirmed case values were small. In outbreak prediction, even a small absolute difference between observed and predicted cases can produce a large percentage error when the true case count is close to zero. For this reason, MAE, RMSE, and R2 were more useful than MAPE for comparing the models in this study.

## 5. Improved Modelling Experiments

Additional experiments were conducted to improve the R2 score while preserving comparison with the original negative R2 results. These experiments retained the filtering rule that removed only records where confirmed_cases, suspected_cases, deaths, and cfr were all zero. The improved setup then introduced a log1p(confirmed_cases) target transformation, a true year-based holdout, expanded lag and rolling features for confirmed cases, suspected cases, deaths, and CFR, XGBoost hyperparameter tuning, outlier handling by capping the training target at the 99th percentile, and a two-stage XGBoost approach.

For the year-based evaluation, records from 2025-2026 were held out as unseen test data. XGBoost hyperparameters were selected using records up to 2023 for tuning training and 2024 for validation. After expanded feature engineering and filtering, 1,652 records were available. The final year-based experiment used 1,257 records from 2017-2024 for training and 395 records from 2025-2026 for testing. The expanded feature set contained 64 predictors.

**Table 3. Improved model performance using filtered data, expanded features, log target transformation, and year-based holdout**

| Model / Experiment | MAE | RMSE | R2 | MAPE (%) |
| --- | ---: | ---: | ---: | ---: |
| Random Forest with log target and expanded features | 7.2519 | 14.8901 | 0.0230 | 118.3406 |
| Linear Regression with log target and expanded features | 7.3408 | 15.0519 | 0.0016 | 96.4079 |
| Tuned XGBoost with log target and expanded features | 6.9042 | 14.4675 | 0.0776 | 103.8580 |
| Tuned XGBoost with log target, expanded features, and 99th percentile target cap | 6.7567 | 14.4134 | 0.0845 | 99.3478 |
| Two-stage tuned XGBoost classification-regression model | 7.0561 | 14.4301 | 0.0824 | 107.7413 |

The best result under the stricter year-based holdout was obtained by the tuned XGBoost model with log transformation, expanded features, and 99th percentile target capping. This model achieved an R2 of 0.0845, MAE of 6.7567, RMSE of 14.4134, and MAPE of 99.3478%. The selected XGBoost parameters were max_depth=4, learning_rate=0.03, n_estimators=600, min_child_weight=3, subsample=0.9, colsample_bytree=0.9, and reg_lambda=5.0.

Although the R2 score from the improved year-holdout experiment was lower than the earlier filtered 80:20 XGBoost R2 of 0.3201, the comparison is stricter because the model was evaluated on later years that were fully unseen during training. The result remained substantially better than the original all-record XGBoost R2 of -1.3244 and Random Forest R2 of -1.2963. This shows that filtering non-informative records, expanding outbreak-related features, transforming the target, and tuning XGBoost improved generalization compared with the original negative R2 models, even under a more realistic future-year test split.

## 6. Discussion

The results showed that dataset consistency had a strong effect on model evaluation. The original dataset was useful for representing the full surveillance context, including periods with no recorded outbreak activity. However, because many records contained no outbreak signal, the models struggled to generalize when evaluated using R2. The filtered dataset provided a more focused modelling scenario by retaining only records with at least one meaningful outbreak indicator.

The improved performance of XGBoost on the filtered dataset suggested that gradient-boosted trees were better suited to learning non-linear relationships in active outbreak records. These relationships may involve interactions between previous case counts, seasonal timing, state-level patterns, and environmental conditions. Random Forest also benefited from filtering, but it did not perform as well as XGBoost in the filtered run.

The improved experiments showed that evaluation design also strongly influenced the reported metrics. The filtered 80:20 split gave the highest R2 value, with XGBoost reaching 0.3201. However, the year-based holdout was more realistic for forecasting because it tested the model on future years. Under that stricter condition, the best R2 was lower at 0.0845, but it remained positive and improved clearly over the original negative R2 scores. This suggests that the original negative R2 values were partly caused by the sparse all-record dataset and limited feature representation, while the remaining low R2 under year-based testing reflects the real difficulty of forecasting outbreak counts across future periods.

The log target transformation and 99th percentile target cap improved error stability by reducing the influence of extreme outbreak spikes during training. The two-stage classification-regression model also produced a positive R2, but it did not outperform the capped tuned XGBoost model. This indicates that separating outbreak occurrence from outbreak size may be useful, but the current dataset still benefits most from a tuned single XGBoost regression model with transformed targets and richer lag features.

Overall, the comparison indicated that removing records where confirmed cases, suspected cases, deaths, and CFR were all zero produced a more informative training set for outbreak-severity prediction. The best improved model was the capped tuned XGBoost model evaluated on the 2025-2026 holdout. The original dataset remains useful for surveillance coverage and operational monitoring, but filtered and feature-expanded modelling provides a stronger basis for comparing predictive performance on records with meaningful outbreak activity.
