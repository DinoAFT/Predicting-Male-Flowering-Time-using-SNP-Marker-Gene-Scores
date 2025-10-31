import numpy as np
import pandas as pd
import time as time
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import SequentialFeatureSelector as SFS
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.linear_model import ElasticNet
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_squared_error


maize = pd.read_sas('maize.sas7bdat')

# Pre-processing: drop missing data rows and identifier features

maize = maize.dropna()
print(maize.shape)

maize = maize.drop(['Geno_Code', 'pop', 'Entry'],axis=1)

print(maize.head())
print(maize.shape)

# Split Data into training and Test

# Isolate target and features respectively
Y = maize.loc[:, 'DtoA']
X = maize.loc[:, maize.columns != 'DtoA']

# Split features and target into test and training data
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.3,
    random_state=42
)

# Standardize the Features (use scaled features from here on)

scaler = StandardScaler()

scaler.fit(X_train)

X_train_std = scaler.transform(X_train)
X_test_std = scaler.transform(X_test)

X_train_std = pd.DataFrame(X_train_std, columns=X_train.columns)
X_test_std = pd.DataFrame(X_test_std, columns=X_test.columns)

# Set 5-fold split for cv
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Set parameter grid for ridge regression and the lasso
param_grid = {
    'alpha': np.logspace(-4, 10, 100) # 100 values between 0.0001 and 10^10
}

# Ridge Regression

start_time = time.time()

ridge = Ridge()

grid_search = GridSearchCV(
    estimator=ridge,
    param_grid=param_grid,
    scoring='neg_mean_squared_error',
    cv=cv,
    verbose=0,
    n_jobs=-1
)

# Search for best lambda value
print("Starting GridSearchCV...")
grid_search.fit(X_train_std, Y_train)
print("GridSearchCV complete.")

best_alpha = grid_search.best_params_['alpha']
print(f"\nOptimal Ridge alpha (regularization strength): {best_alpha:.4f}")

best_neg_mse = grid_search.best_score_
print(f"Best CV Score (Negated MSE): {best_neg_mse:.4f}")

best_rmse = np.sqrt(-best_neg_mse)
print(f"**Root Mean Squared Error (RMSE) for the optimal alpha: {best_rmse:.4f}**")

end_time = time.time()
# Get runtime of ridge regression cross-validation
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds")

# Run ridge on test set and get estimated test RMSE
final_ridge_model = Ridge(alpha=best_alpha)

final_ridge_model.fit(X_train_std, Y_train)

# Predict test responses and get RMSE
Y_pred_test = final_ridge_model.predict(X_test_std)

mse_test_ridge = mean_squared_error(Y_test, Y_pred_test)
rmse_test_ridge = np.sqrt(mse_test_ridge)

print("\n--- Test Set Performance ---")
print(f"Chosen Alpha: {best_alpha}")
print(f"Test Set MSE: {mse_test_ridge:.4f}")
print(f"**Test Set RMSE:** **{rmse_test_ridge:.4f}**")

# The Lasso

start_time = time.time()

lasso = Lasso(max_iter=10000)

grid_search_lasso = GridSearchCV(
    estimator=lasso,
    param_grid=param_grid,
    scoring='neg_mean_squared_error',
    cv=cv,
    verbose=1,
    n_jobs=-1
)

# Search for best lambda value
print("Starting Lasso GridSearchCV (5-fold cross-validation)...")
grid_search_lasso.fit(X_train_std, Y_train)
print("GridSearchCV complete.")

best_alpha_lasso = grid_search_lasso.best_params_['alpha']
print(f"\nOptimal Lasso alpha: {best_alpha_lasso:.6f}")
best_neg_mse_lasso = grid_search_lasso.best_score_

best_rmse_lasso = np.sqrt(-best_neg_mse_lasso)
print(f"**Cross-Validation RMSE for the optimal alpha: {best_rmse_lasso:.4f}**")

end_time = time.time()
# Get runtime of lasso cross-validation
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds")

# Get estimated test RMSE
final_lasso_model = Lasso(alpha=best_alpha_lasso)

final_lasso_model.fit(X_train_std, Y_train)

# Predict response and get test RMSE
Y_pred_test_lasso = final_lasso_model.predict(X_test_std)

test_mse_lasso = mean_squared_error(Y_test, Y_pred_test_lasso)
test_rmse_lasso = np.sqrt(test_mse_lasso)

print(f"\n**Final Test Set RMSE:** **{test_rmse_lasso:.4f}**")

# Count final number of features selected
coefficients = final_lasso_model.coef_
non_zero_features = np.sum(coefficients != 0)
print(non_zero_features)

# Forward Stepwise Regression (MSE CV)

# Fit linear model and run forward stepwise regression
lr = LinearRegression(fit_intercept=True)

start_time = time.time()

sfs = SFS(
    estimator=lr,
    n_features_to_select='auto',
    direction='forward',
    scoring='neg_mean_squared_error',
    cv=cv,
    n_jobs=-1,
    tol=0.01
)

sfs.fit(X_train_std, Y_train)

selected_features_idx = sfs.get_support(indices=True)
selected_features = X_train_std.columns[selected_features_idx].tolist()
print(f"**Optimal Number of Features:** {len(selected_features)}")

end_time = time.time()
# Get runtime of forward selection cross-validation
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds")

# Get RMSE (CV)
X_train_final_bic = X_train_std[selected_features]
X_test_final_bic = X_test_std[selected_features]\
    
final_model = LinearRegression(fit_intercept=True)
final_model.fit(X_train_final_bic, Y_train)

cv_scores = cross_val_score(
    final_model, 
    X_train_final_bic, 
    Y_train, 
    cv=cv, 
    scoring='neg_mean_squared_error',
    n_jobs=-1
)
cv_rmse = np.sqrt(-cv_scores.mean())

print(f"**Cross-Validation RMSE (Training Data):** {cv_rmse:.4f}")

# Calculate test RMSE
Y_pred_test = final_model.predict(X_test_final_bic)
test_rmse = np.sqrt(mean_squared_error(Y_test, Y_pred_test))

print(f"**Test RMSE (Held-Out Data):** {test_rmse:.4f}")

# Elastic Net

elastic_net = ElasticNet(max_iter=10000, random_state=42)
# Parameter Grid for Elastic Net
param_grid_en = {
    # alpha: degree of regularization
    'alpha': np.logspace(-4, 0, 10), # Example: 10 values from 0.0001 to 1.0
    # l1_ratio: Mixing parameter (ridge 0, lasso 1)
    'l1_ratio': [0.0, 0.25, 0.5, 0.75, 1.0] # Test common ratios
}

start_time = time.time()

# Fit elastic net and tune parameters
grid_search_en = GridSearchCV(
    estimator=elastic_net,
    param_grid=param_grid_en,
    scoring='neg_mean_squared_error',
    cv=cv,
    verbose=1,
    n_jobs=-1
)

print("Starting Elastic Net GridSearchCV (5-fold cross-validation)...")
grid_search_en.fit(X_train_std, Y_train)
print("GridSearchCV complete.")

best_params = grid_search_en.best_params_
best_alpha_en = best_params['alpha']
best_l1_ratio_en = best_params['l1_ratio']

print("\n--- Hyperparameter Tuning Results ---")
print(f"Optimal Alpha: {best_alpha_en:.4f}")
print(f"Optimal L1 Ratio: {best_l1_ratio_en:.2f}")

# Cross-Validation MSE
best_neg_mse_cv = grid_search_en.best_score_
# Convert to RMSE for comparison
best_rmse_cv = np.sqrt(-best_neg_mse_cv) 
print(f"Cross-Validation RMSE: {best_rmse_cv:.4f}")

end_time = time.time()
# Get runtime of elastic net cross-validation
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds")

# Fit final model and get test RMSE
final_en_model = ElasticNet(
    alpha=best_alpha_en,
    l1_ratio=best_l1_ratio_en,
    max_iter=10000,
    random_state=42
)

final_en_model.fit(X_train_std, Y_train)

Y_pred_test_en = final_en_model.predict(X_test_std)

# Calculate the final Test Set MSE
test_mse_en = mean_squared_error(Y_test, Y_pred_test_en)
test_rmse_en = np.sqrt(test_mse_en)

print("\n--- Final Test Set Performance ---")
print(f"**Test Set MSE:** **{test_mse_en:.4f}**")
print(f"Test Set RMSE: {test_rmse_en:.4f}")

# Count non-zero (efectively non-zero) coefficients
coefficients = final_en_model.coef_
tolerance = 1e-4 
non_zero_parameters = np.sum(np.abs(coefficients) > tolerance)
print("\n--- Elastic Net Feature Selection Results ---")
print(f"Total Features in Data: {len(coefficients)}")
print(f"**Number of Non-Zero Parameters: {non_zero_parameters}**")

# Principal Component Regression (PCR)

pcr_pipeline = Pipeline([
    ('pca', PCA()),
    ('regressor', LinearRegression())
])

num_components = np.arange(5,505,5)
print(num_components)
# Possible values of M (# of components), out parameter
param_grid_pcr = {
    'pca__n_components': np.arange(5,505,5)
}

start_time = time.time()

# Fit PCR and tune parameters
grid_search_pcr = GridSearchCV(
    estimator=pcr_pipeline,
    param_grid=param_grid_pcr,
    scoring='neg_mean_squared_error',
    cv=cv,
    verbose=1,
    n_jobs=-1
)

print("Starting PCR GridSearchCV (Tuning M, number of components)...")
grid_search_pcr.fit(X_train_std, Y_train)
print("GridSearchCV complete.")

# Get RMSE (CV) and Optimal M
best_M = grid_search_pcr.best_params_['pca__n_components']
best_neg_mse_cv = grid_search_pcr.best_score_
best_rmse_cv = np.sqrt(-best_neg_mse_cv) 

print("\n--- Hyperparameter Tuning Results (PCR) ---")
print(f"Optimal Number of Components (M): {best_M}")
print(f"**Cross-Validation RMSE:** **{best_rmse_cv:.4f}**")

end_time = time.time()
# Get runtime of PCR cross-validation
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds")

# Get test RMSE
final_pcr_model = grid_search_pcr.best_estimator_

Y_pred_test_pcr = final_pcr_model.predict(X_test_std)

# Calculate the final Test Set MSE and RMSE
test_mse_pcr = mean_squared_error(Y_test, Y_pred_test_pcr)
test_rmse_pcr = np.sqrt(test_mse_pcr)

print("\n--- Final Test Set Performance ---")
print(f"Features (M) used in Final Model: {best_M}")
print(f"**Test Set MSE:** **{test_mse_pcr:.4f}**")
print(f"Test Set RMSE: {test_rmse_pcr:.4f}")

# Partial Least Squares (PLS)

pls_pipeline = Pipeline([
    ('pls', PLSRegression())
])

# Possible values of M (# of components), out parameter
param_grid_pls = {
    'pls__n_components': np.arange(5,505,5)
}

start_time = time.time()

# Fit PLS and tune hyperparameters
grid_search_pls = GridSearchCV(
    estimator=pls_pipeline,
    param_grid=param_grid_pls,
    scoring='neg_mean_squared_error',
    cv=cv,
    verbose=1,
    n_jobs=-1
)

print("Starting PLS GridSearchCV (Tuning M, number of components)...")
grid_search_pls.fit(X_train_std, Y_train)
print("GridSearchCV complete.")

# Get RMSE and optimal M (number of components)
best_M = grid_search_pls.best_params_['pls__n_components']
best_neg_mse_cv = grid_search_pls.best_score_
best_rmse_cv = np.sqrt(-best_neg_mse_cv) 

print("\n--- Hyperparameter Tuning Results (PLS) ---")
print(f"Optimal Number of Components (M): {best_M}")
print(f"**Cross-Validation RMSE:** **{best_rmse_cv:.4f}**")

end_time = time.time()
# Get runtime of PCR cross-validation
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds")

# Get test RMSE
final_pls_model = grid_search_pls.best_estimator_

Y_pred_test_pls = final_pls_model.predict(X_test_std)

# Calculate the final Test Set MSE and RMSE
test_mse_pls = mean_squared_error(Y_test, Y_pred_test_pls)
test_rmse_pls = np.sqrt(test_mse_pls)

print("\n--- Final Test Set Performance ---")
print(f"Features (M) used in Final Model: {best_M}")
print(f"**Test Set MSE:** **{test_mse_pls:.4f}**")
print(f"Test Set RMSE: {test_rmse_pls:.4f}")

# Bar Plot comparing RMSE (CV) and test RMSE across methods

models = ['Forward Selection', 'Ridge', 'Lasso', 'Elastic Net', 'PCR', 'PLS']
cv_rmse = [3.4539, 3.5763, 3.5888, 3.5868, 3.5854, 3.6812]
test_rmse = [3.6367, 3.5304, 3.5247, 3.5257, 3.5317, 3.5947]

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

rects1 = ax.bar(x + width/2, cv_rmse, width, label='Cross-Validated RMSE', 
                capsize=5, color='lightcoral')

rects2 = ax.bar(x - width/2, test_rmse, width, label='Test RMSE', color='skyblue')

# 3. Add labels, title, and formatting
ax.set_ylabel('Root Mean Squared Error (RMSE)')
ax.set_xlabel('Model')
ax.set_title('Test vs. Cross-Validated RMSE Across Different Models')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left') 
plt.tight_layout()
ax.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()
