# ==================================================
# 0. Load Libraries
# ==================================================
library(doParallel)
library(caret)
library(ROSE)
library(xgboost)
library(randomForest)
library(pROC)
library(lightgbm)
library(e1071)
library(dplyr)
library(Matrix)
library(glmnet) # Required for LASSO

# Setup Parallel Processing
cores <- parallel::detectCores()
cl <- makeCluster(cores - 1) 
registerDoParallel(cl)

# ==================================================
# 1. Data Loading & Preprocessing
# ==================================================
# Load the Hybrid Imputed Dataset
nhanes_ckd <- data_hybrid_final

# Rename Target Variable to 'y'
colnames(nhanes_ckd)[colnames(nhanes_ckd) == "CKD_Binary"] <- "y"

# Ensure Target is Factor
nhanes_ckd$y <- as.factor(nhanes_ckd$y)

# Split data into training (75%) & testing (25%)
set.seed(232)
trainIndex <- createDataPartition(nhanes_ckd$y, p = 0.75, list = FALSE)
trainData <- nhanes_ckd[trainIndex, ]
testData  <- nhanes_ckd[-trainIndex, ]

cat("Initial Class Distribution:\n")
print(table(trainData$y))

# ==================================================
# 2. Feature Selection using LASSO
# ==================================================
cat("Running LASSO for Feature Selection...\n")

# Prepare matrix for glmnet (requires numeric matrix, not data frame)
# We exclude the target 'y'
x_lasso <- model.matrix(y ~ . - 1, data = trainData)
y_lasso <- trainData$y

set.seed(285)
# Run Cross-Validation to find optimal Lambda
cv_lasso <- cv.glmnet(x_lasso, y_lasso, family = "binomial", alpha = 1, type.measure = "auc")

# Get the variables retained at Lambda.min (optimal performance)
# or Lambda.1se (more regularized/parsimonious model)
selected_coefs <- coef(cv_lasso, s = "lambda.min")

# Extract non-zero coefficient names (excluding Intercept)
selected_features_lasso <- rownames(selected_coefs)[which(selected_coefs != 0)]
selected_features_lasso <- selected_features_lasso[selected_features_lasso != "(Intercept)"]

cat("🔹 LASSO Selected Features:", length(selected_features_lasso), "variables\n")
print(selected_features_lasso)

# Subset data to LASSO-selected features plus outcome
# Note: model.matrix might add backticks or change names slightly, so we ensure matching
# We intersect with original column names to be safe
valid_features <- intersect(names(trainData), selected_features_lasso)

trainData <- trainData[, c(valid_features, "y")]
testData  <- testData[, c(valid_features, "y")]

# ==================================================
# 3. Handle Imbalance (ROSE)
# ==================================================
set.seed(123)
# Apply ROSE to generate a balanced training set
trainData_balanced <- ROSE(y ~ ., data = trainData, seed = 75)$data

cat("Balanced Class Distribution:\n")
print(table(trainData_balanced$y))

# ==================================================
# 4. Data Preparation for Models
# ==================================================

# A. Numeric format for XGBoost / LightGBM
trainData_bal_numeric <- trainData_balanced
testData_num <- testData

# Convert factors to numeric (0 and 1)
trainData_bal_numeric$y <- as.numeric(trainData_bal_numeric$y) - 1
testData_num$y <- as.numeric(testData_num$y) - 1

# Create Matrices
X_train <- as(model.matrix(y ~ . - 1, data = trainData_bal_numeric), "dgCMatrix")
X_test  <- as(model.matrix(y ~ . - 1, data = testData_num), "dgCMatrix")

y_train_num <- trainData_bal_numeric$y
y_test_num  <- testData_num$y

# Calculate scale_pos_weight
pos_weight <- sum(y_train_num == 0) / sum(y_train_num == 1)

# B. Factor format for RF, Logistic, SVM
trainData_bal_factor <- trainData_balanced
testData_factor <- testData

# ==================================================
# 5. Model Training & Evaluation
# ==================================================

# --- Model 1: XGBoost ---
xgb_params <- list(
  objective = "binary:logistic",
  eval_metric = "auc",
  max_depth = 6,
  eta = 0.05,
  colsample_bytree = 0.8,
  subsample = 0.8,
  min_child_weight = 1
)

dtrain <- xgb.DMatrix(data = X_train, label = y_train_num)
dtest  <- xgb.DMatrix(data = X_test, label = y_test_num)

set.seed(123)
xgb_model <- xgb.train(
  params = xgb_params,
  data = dtrain,
  nrounds = 1000,
  watchlist = list(train = dtrain, test = dtest),
  early_stopping_rounds = 50,
  verbose = 0
)

xgb_probs <- predict(xgb_model, dtest)
xgb_class <- ifelse(xgb_probs > 0.5, 1, 0)
xgb_cm <- confusionMatrix(factor(xgb_class, levels=c(0,1)), factor(y_test_num, levels=c(0,1)))
xgb_auc <- pROC::auc(roc(y_test_num, xgb_probs, quiet=TRUE))

# --- Model 2: Random Forest ---
set.seed(123)
rf_model <- randomForest(y ~ ., data = trainData_bal_factor, ntree = 500)
rf_probs <- predict(rf_model, newdata = testData_factor, type = "prob")[,2]
rf_class <- ifelse(rf_probs > 0.5, 1, 0)
rf_cm <- confusionMatrix(factor(rf_class, levels=c(0,1)), factor(testData_factor$y, levels=c(0,1)))
rf_auc <- pROC::auc(roc(as.numeric(testData_factor$y)-1, rf_probs, quiet=TRUE))

# --- Model 3: Logistic Regression ---
log_model <- glm(y ~ ., data = trainData_bal_factor, family = binomial())
log_probs <- predict(log_model, newdata = testData_factor, type = "response")
log_class <- ifelse(log_probs > 0.5, 1, 0)
log_cm <- confusionMatrix(factor(log_class, levels=c(0,1)), factor(testData_factor$y, levels=c(0,1)))
log_auc <- pROC::auc(roc(as.numeric(testData_factor$y)-1, log_probs, quiet=TRUE))

# --- Model 4: LightGBM ---
lgb_train <- lgb.Dataset(data = X_train, label = y_train_num)
lgb_valid <- lgb.Dataset(data = X_test, label = y_test_num)

lgb_params <- list(
  objective = "binary",
  metric = "auc",
  learning_rate = 0.05,
  num_leaves = 31
)

lgb_model <- lgb.train(
  params = lgb_params,
  data = lgb_train,
  nrounds = 500,
  valids = list(valid = lgb_valid),
  early_stopping_rounds = 50,
  verbose = -1
)

lgb_probs <- predict(lgb_model, X_test)
lgb_class <- ifelse(lgb_probs > 0.5, 1, 0)
lgb_cm <- confusionMatrix(factor(lgb_class, levels=c(0,1)), factor(y_test_num, levels=c(0,1)))
lgb_auc <- pROC::auc(roc(y_test_num, lgb_probs, quiet=TRUE))

# --- Model 5: SVM ---
set.seed(895)
svm_model <- svm(y ~ ., data = trainData_bal_factor, probability = TRUE)
svm_pred <- predict(svm_model, newdata = testData_factor, probability = TRUE)
svm_probs <- attr(svm_pred, "probabilities")[, "1"]
svm_class <- ifelse(svm_probs > 0.5, 1, 0)
svm_cm <- confusionMatrix(factor(svm_class, levels=c(0,1)), factor(testData_factor$y, levels=c(0,1)))
svm_auc <- pROC::auc(roc(as.numeric(testData_factor$y)-1, svm_probs, quiet=TRUE))

# ==================================================
# 6. Final Metrics Table
# ==================================================
metrics_df <- data.frame(
  Model = c("XGBoost", "Random Forest", "Logistic Regression", "LightGBM", "SVM"),
  Accuracy    = c(xgb_cm$overall["Accuracy"], rf_cm$overall["Accuracy"], log_cm$overall["Accuracy"], lgb_cm$overall["Accuracy"], svm_cm$overall["Accuracy"]),
  Sensitivity = c(xgb_cm$byClass["Sensitivity"], rf_cm$byClass["Sensitivity"], log_cm$byClass["Sensitivity"], lgb_cm$byClass["Sensitivity"], svm_cm$byClass["Sensitivity"]),
  Specificity = c(xgb_cm$byClass["Specificity"], rf_cm$byClass["Specificity"], log_cm$byClass["Specificity"], lgb_cm$byClass["Specificity"], svm_cm$byClass["Specificity"]),
  Precision   = c(xgb_cm$byClass["Pos Pred Value"], rf_cm$byClass["Pos Pred Value"], log_cm$byClass["Pos Pred Value"], lgb_cm$byClass["Pos Pred Value"], svm_cm$byClass["Pos Pred Value"]),
  F1_Score    = c(
    2 * (xgb_cm$byClass["Pos Pred Value"] * xgb_cm$byClass["Sensitivity"]) / (xgb_cm$byClass["Pos Pred Value"] + xgb_cm$byClass["Sensitivity"]),
    2 * (rf_cm$byClass["Pos Pred Value"] * rf_cm$byClass["Sensitivity"]) / (rf_cm$byClass["Pos Pred Value"] + rf_cm$byClass["Sensitivity"]),
    2 * (log_cm$byClass["Pos Pred Value"] * log_cm$byClass["Sensitivity"]) / (log_cm$byClass["Pos Pred Value"] + log_cm$byClass["Sensitivity"]),
    2 * (lgb_cm$byClass["Pos Pred Value"] * lgb_cm$byClass["Sensitivity"]) / (lgb_cm$byClass["Pos Pred Value"] + lgb_cm$byClass["Sensitivity"]),
    2 * (svm_cm$byClass["Pos Pred Value"] * svm_cm$byClass["Sensitivity"]) / (svm_cm$byClass["Pos Pred Value"] + svm_cm$byClass["Sensitivity"])
  ),
  AUC         = c(xgb_auc, rf_auc, log_auc, lgb_auc, svm_auc)
)

metrics_df[,-1] <- round(metrics_df[,-1], 4)

stopCluster(cl)
registerDoSEQ()

print(metrics_df)
