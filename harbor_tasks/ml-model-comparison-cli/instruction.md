Compare two classifiers with nested 5x2 cross-validation and statistical tests.
 
You are required to create a Python CLI at /app/cli.py that:
Loads a binary classification dataset from /app/data.csv. The dataset (csv) must contain a "target" column with class labels along with any number of features as columns.
Perform comparisons of two classifiers (e.g. logistic regression vs random forest) with stratified 5x2 cross-validation framework (5 rounds with 2 train/test splits).
For every one of the 10 folds, calculate both ROC-AUC and F1 score for both classifiers and saves the differences (model_b - model_a).
Collate metrics across folds and compute 95% BCa bootstrap confidence intervals for the mean ROC-AUC and mean F1 of each model.
Conduct Dietterich’s 5x2cv paired t-test on the F1 score differences and employ a DeLong style AUC with bootstrap significance test. for AUC using a paired bootstrap over the per-fold AUC differences.
Generate a JSON /app/results.json with:
"metadata": shape of dataset, features, models, random seed, CV scheme.
"folds": an array of 10 records, each containing metrics for the corresponding fold.
"summary": mean metrics per model along with confidence intervals.
"statistics": p-values for both Dietterich and DeLong tests.
If /app/data.csv is missing, the oracle will create a synthetic binary classification dataset, and will run the CLI to create /app/results.json.