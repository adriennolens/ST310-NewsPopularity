library(ggplot2)
library(dplyr)
library(tidyverse)
library(splines)
library(xgboost)
library(randomForest)
library(rpart) #for recursive partitioning 
library(glmnet)

# Setting working directory
#get working directory
getwd()

#set working directory 
setwd("/Users/peronal/Desktop/IMPORTANT DOCS/LSE/LSE_Code/ST310/ST310-NewsPopularity")

# Reading the file
df <- read.csv("OnlineNewsPopularity.csv")
dim(df)
head(df)
colnames(df)

# ===============================================================
# DATA CLEANING
# ===============================================================

# There are no missing values (aligns with the website)
sum(is.na(df))

# Dropping non-predictive columns
# We can consider keeping timedelta if we wanted to create a time-based train-test split
# To be discussed - I don't think it's necessary
df$url <- NULL
df$timedelta <- NULL

# Redundant columns - captured by an exact function other columns
# is_weekend = weekday_is_saturday + weekday_is_sunday
df$is_weekend <- NULL

# Drop rows where LDA doesn't sum to one (only one row dropped)
lda_cols <- c("LDA_00", "LDA_01", "LDA_02", "LDA_03", "LDA_04")
df$lda_sum <- rowSums(df[, lda_cols])
df <- df[df$lda_sum > 0.999, ]
df$lda_sum <- NULL
nrow(df)

# LDA_04 = 1 - LDA_00 - LDA_01 - LDA_02 - LDA_03
df$LDA_04 <- NULL

# kw_* and self_referenced_* are kept
# The dataset creation methodology can be found here:
# https://scispace.com/pdf/a-proactive-intelligent-decision-support-system-for-4o1a2ppksa.pdf

# The paper (Fernandes et al. (2015)) explain that the kw_*, self_reference_* and 
# LDA features as are computed from information available before publication. 
# We take this as given, but as a robustness check we can also fit models without 
# the kw_* columns - a large drop in predictive performance on a held-out dataset
# likely indicates that the predictive power of kw_* columns predictive power comes 
# from information that wouldn’t exist at prediction time. We can also consider 
# the case that they hold a lot of predictive power.


# ===============================================================
# LOGGING SHARES
# ===============================================================

# We had the worry that maybe shares were skewed
# The following shows that logging the number of shares produces less skewed results.
# table(df$shares)
summary(df$shares)
max(df$shares)

ggplot(df, aes(x = shares)) +
  geom_histogram(binwidth = 100) +
  coord_cartesian(xlim = c(0, 10000)) +
  labs(title = "Shares Distribution", x = "Shares", y = "Count")

ggplot(df, aes(x = shares)) +
  geom_histogram(bins = 50) +
  scale_x_log10() +
  labs(title = "Shares Distribution", x = "Shares", y = "Count")

df$log_shares <- log(df$shares)
df$shares <- NULL 

# ===============================================================
# CREATING THE TRAIN/TEST SPLIT
# ===============================================================

# Set the seed for the permutation
set.seed(888)
n <- nrow(df)

idx_order <- sample(n)

# Create the 60/20/20 train/validation/test split
n_train       <- floor(0.6 * n)
n_tune  <- floor(0.2 * n)

idx_train <- idx_order[1:n_train]
idx_tune   <- idx_order[(n_train + 1):(n_train + n_tune)]
idx_test  <- idx_order[(n_train + n_tune + 1):n]

# Ensure everyone has the same split
stopifnot(sum(idx_test) == 158605088)

train <- df[idx_train, ]
tune   <- df[idx_tune, ]
test  <- df[idx_test, ]

# Check that the proportions match (ensures code makes sense)
length(idx_train) / n
length(idx_tune) / n
length(idx_test) / n

# Checks that the 3 sets have similar descriptive statistics
summary(train$log_shares)
summary(tune$log_shares)
summary(test$log_shares)


# ===============================================================
# SETTING THE SCORING
# ===============================================================

# 1. Helper functions

# Mean squared error: average of the squared prediction errors
mse <- function(y, pred) mean((y - pred)^2)

# Standard error: how uncertain the MSE is
se_loss <- function(y, pred) sd((y - pred)^2) / sqrt(length(y))

# Builds a row for the leaderboard
# Includes the competitor's name, its MSE on the tuning set and the MSE's SE
score <- function(name, pred)
  tibble(competitor = name, tune_mse = mse(y_tune, pred), se = se_loss(y_tune, pred))

# Initialise leaderboard
lb <- data.frame(
  competitor = character(),
  tune_mse = numeric(),
  se = numeric()
)

# 2. Data prep

# All columns left are set as features/predictors
feat <- setdiff(colnames(df), "log_shares")

# Labelling the outcome for training and tuning sets
y_train = train$log_shares
y_tune = tune$log_shares

# Mean and std of predictors from training data only
mu <- colMeans(train[, feat])
s <- apply(train[, feat], 2, sd)

# Rescale each column to mean 0, sd 1 so no feature dominates the distances just because of its units
X_train <- scale(train[, feat], mu, s)
X_tune <- scale(tune[, feat], mu, s)


# ===============================================================
# FITTING THE COMPETITORS
# ===============================================================

# ===============================================================
# 1. Multiple Linear Regression with Gradient Descent
# ===============================================================

# Reference: Week 4 Seminar Notebook

# Method:
# 1) Set up MLR and implement full-batch gradient descent
# 2) Calculate curvatures to choose three safe step sizes and check 
#    convergence over 500 iterations as a convergence diagnostic
# 3) Chose the step size with the smallest final gradient norm,
#    so choosing the one with fastest progress towards the training-loss minimum
# 4) Keep that step size from 3) fixed and use early stopping to tune the 
#    number of iterations (by choosing the step with the lowest tuning MSE)

# standardised training predictors, add col for intercept
X <- cbind(1, X_train)
y <- y_train
n <- nrow(X) 

ls_loss <- function(X, y, beta) {
  pred <- X %*% beta
  mse(y, pred)
}

# one coeff per col in X, all 0 at first
beta0 <- rep(0, ncol(X))

# training loss with these starting coeffs
ls_loss(X, y, beta0)

ls_grad <- function(X, y, beta) {-2 * t(X) %*% (y - X %*% beta) / nrow(X)}

# gradient descent
g0 <- ls_grad(X, y, beta0)
head(g0)

gradient_descent <- function(X, y, loss, grad, gamma, steps, beta0 = rep(0, ncol(X))) {
  beta <- beta0
  losses <- numeric(steps)
  grad_norms <- numeric(steps)
  g <- grad(X, y, beta)
  for (t in 1:steps) {
    beta <- beta - gamma * g
    g <- grad(X, y, beta)          # the gradient at the new beta: used for the record and for the next step
    losses[t] <- loss(X, y, beta)
    grad_norms[t] <- sqrt(sum(g^2))
  }
  list(beta = as.vector(beta), losses = losses, grad_norms = grad_norms)
}

# choose a safe step --> use curvatures of the se loss
curvatures <- eigen(2 * t(X) %*% X / n)$values
gamma <- 1 / max(curvatures)
gamma

# original gamma is 0.08091432
# compare with two other "safe" learning rates
# safe would be: 0 < learning rate < 2*gamma = 0.1618286
gammas <- c(gamma / 2, gamma, 1.5 * gamma)

# compare learning rates over fixed 500 iterations 
fits <- lapply(gammas, function(g) {
  gradient_descent(
    X = X,
    y = y,
    loss = ls_loss,
    grad = ls_grad,
    gamma = g,
    steps = 500
  )
})

names(fits) <- c("half", "original", "1.5 times")

comparison <- data.frame(
  learning_rate = gammas,
  final_loss = sapply(fits, function(f) tail(f$losses, 1)),
  final_gradient = sapply(fits, function(f) tail(f$grad_norms, 1))
)
comparison

# CAN REMOVE THIS 
# visualise comparison
paths <- bind_rows(lapply(seq_along(gammas), function(i) {
  f <- fits[[i]]
  
  data.frame(
    gamma = factor(gammas[i]),
    step = seq_along(f$losses),
    loss = f$losses,
    grad_norm = f$grad_norms
  )
}))
# the 1.5-times rate reaches the smallest gradient norm, 
# so choose this for faster convergence

# training loss against iteration
ggplot(paths, aes(step, loss, colour = gamma)) +
  geom_line() +
  scale_y_log10() + scale_colour_discrete(
    name = "Learning rate",
    labels = c("Half", "Original", "1.5 times")
  )

# gradient size against iteration
ggplot(paths, aes(step, grad_norm, colour = gamma)) +
  geom_line() +
  scale_y_log10() + scale_colour_discrete(
    name = "Learning rate",
    labels = c("Half", "Original", "1.5 times")
  )

# Tuning: Early Stopping

X_tune_gd <- cbind(1, X_tune)
# use gamma with the smallest final gradient norm 
gamma_es <- 1.5 * gamma

# search up to 5000 iterations to let tuning MSE to reach a minimum
# then choose the steps by the lowest tuning MSE.
steps <- 5000

# start with coeffs at zero
beta_gd <- rep(0, ncol(X))

es_path <- data.frame(step = 1:steps, training = NA_real_, tuning = NA_real_)

# save coeffs so we can get the stopping step
beta_path <- matrix(NA, nrow = steps, ncol = ncol(X))

for (t in 1:steps) {
  beta_gd <- beta_gd - gamma_es * ls_grad(X, y, beta_gd)
  es_path$training[t] <- ls_loss(X, y, beta_gd)
  es_path$tuning[t] <- ls_loss(X_tune_gd, y_tune, beta_gd)
  beta_path[t, ] <- as.vector(beta_gd)
}

# plot both curves
es_path |>
  pivot_longer(-step, names_to = "error") |>
  ggplot(aes(step, value, colour = error)) +
  geom_line() +
  scale_x_log10() +
  scale_colour_viridis_d(end = 0.7) +
  labs(y = "mean squared error")
# no real difference tbf maybe can remove this plot

best_step <- es_path$step[which.min(es_path$tuning)]
best_step
es_path[best_step, ]
# step 1252 gives the lowest tuning MSE.

beta_best <- beta_path[best_step, ]

# add to leaderbod
pred_gd_tune <- as.vector(X_tune_gd %*% beta_best)

lb <- lb |> filter(competitor != "linear reg (grad desc)")
lb <- bind_rows(lb, score("linear reg (grad desc)", pred_gd_tune))
lb

# ===============================================================
# 2. Ridge & Lasso Regression 
# ===============================================================

# Reference: Week 5 Seminar Notebook

# ----------------------------------------------------------------
# 2A. Ridge Regression
# ----------------------------------------------------------------
# Method:
# 1) Fit ridge regression across a range of lambda values
# 2) Evaluate tuning MSE and select the lambda with the lowest MSE
# 3) If the selected lambda is the smallest tested, extend the range
#    towards zero and repeat the tuning comparison
# 4) Keep the lambda with the lowest tuning MSE

ridge_fit <- glmnet(X_train, y_train, alpha = 0, standardize = FALSE)
# X-train already standardised

ridge_tune <- apply(predict(ridge_fit, X_tune),2,function(pred) mse(y_tune, pred))
lam_best_ridge <- ridge_fit$lambda[which.min(ridge_tune)]
lam_best_ridge
min(ridge_tune)

# see where result came from from tested
range(ridge_fit$lambda)
which.min(ridge_tune)

# lowest tuning MSE of 0.7892147 occured when lambda = 0.02055345, which was the smallest
# penalty tested so far (the 100th model). Therefore, extend the search to smaller 
# penalties to check whether less shrinkage (even smaller lambda) improves tuning performance

# extending to smaller penalties including 0 as the endpoint
ridge_lambdas <- sort(
  unique(c(ridge_fit$lambda,lam_best_ridge * c(0.1, 0.01, 0.001),0)),
  decreasing = TRUE
)

ridge_fit <- glmnet(X_train, y_train, alpha = 0, lambda = ridge_lambdas, standardize = FALSE)
ridge_tune <- apply(predict(ridge_fit, X_tune),2,function(pred) mse(y_tune, pred))
lam_best_ridge <- ridge_fit$lambda[which.min(ridge_tune)]
lam_best_ridge
min(ridge_tune)

# the lowest tuning MSE occurs at lambda = 0
# so the tuning set favours no ridge penalty among the values tested
# this is the unpenalised endpoint of the ridge search

# add to leaderboard
pred_ridge_tune <- as.vector(predict(ridge_fit, X_tune, s = lam_best_ridge))

lb <- lb |> filter(competitor != "ridge")
lb <- bind_rows(lb, score("ridge", pred_ridge_tune))

# ----------------------------------------------------------------
# 2B. Lasso Regression
# ----------------------------------------------------------------

# Method:
# 1) Fit lasso regression across a range of lambda values
# 2) Evaluate tuning MSE and select the lambda with the lowest MSE
# 3) If the selected lambda is the smallest tested, extend the range
#    towards zero and repeat the tuning comparison
# 4) Keep the lambda with the lowest tuning MSE

lasso_fit <- glmnet(X_train, y_train, alpha = 1,standardize = FALSE)
lasso_tune <- apply(predict(lasso_fit, X_tune),2,function(pred) mse(y_tune, pred))

lam_best_lasso <- lasso_fit$lambda[which.min(lasso_tune)]

lam_best_lasso
min(lasso_tune)

# see where result came from from tested
range(lasso_fit$lambda)
which.min(lasso_tune)

# lowest tuning MSE of 0.7879524 occurred when lambda = 0.00009994323,
# which was the smallest penalty tested so far (the 83rd model).
# Therefore, extend the search to smaller penalties to check whether
# less shrinkage (even smaller lambda) improves tuning performance

# extending to smaller penalties including 0 as the endpoint
lasso_lambdas <- sort(
  unique(c(lasso_fit$lambda,lam_best_lasso * c(0.1, 0.01, 0.001),0)),
  decreasing = TRUE
)

lasso_fit <- glmnet(X_train, y_train,alpha = 1,lambda = lasso_lambdas,standardize = FALSE)
lasso_tune <- apply(predict(lasso_fit, X_tune),2,function(pred) mse(y_tune, pred))
lam_best_lasso <- lasso_fit$lambda[which.min(lasso_tune)]

lam_best_lasso
min(lasso_tune)

# the lowest tuning MSE occurs at lambda = 0
# so the tuning set favours no lasso penalty among the values tested
# this is the unpenalised endpoint of the lasso search

# add to leaderboard
pred_lasso_tune <- as.vector(predict(lasso_fit, X_tune, s = lam_best_lasso))

lb <- lb |> filter(competitor != "lasso")
lb <- bind_rows(lb, score("lasso", pred_lasso_tune))
lb

# Comments about Ridge and Lasso:
# Both ridge and lasso selected lambda = 0, suggesting that shrinking
# coefficients did not improve tuning MSE (among the penalties tested).
# A possible reason is that we have around 24k training articles
# and only 56 predictors, giving the model more evidence to distinguish
# patterns from chance, so shrinkage may provide less benefit.

# ===============================================================
# 3. K-NN
# ===============================================================

# k-NN predictor: for each article in Xnew, find the k closest rows of Xtrain and average their outcomes
knn_predict <- function(Xnew, Xtrain, ytrain, k) {
  d2 <- outer(rowSums(Xnew^2), rowSums(Xtrain^2), "+") - 2 * Xnew %*% t(Xtrain)
  apply(d2, 1, function(d) mean(ytrain[order(d)[1:k]]))
}

# Candidate values of k neighbors to try (for tuning)
ks <- c(1, 5, 10, 20, 50, 100, 200)

# Tuning k, checking MSE and finding the k with the lowest MSE
knn_tune <- sapply(ks, function(k) mse(y_tune, knn_predict(X_tune, X_train, y_train, k)))
k_best <- ks[which.min(knn_tune)]

# Quick table of tuning MSE at each k, can see it decrease and increase
rbind(k = ks, tune_mse = round(knn_tune, 3))

# Add to leaderboard
lb <- lb |> filter(competitor != "k-NN")

lb <- bind_rows(lb,score("k-NN", knn_predict(X_tune, X_train, y_train, k_best)))
# ===============================================================
# 4. GAM (Adrien)
# ===============================================================

# ns didn't function for a lot of the columns, so this outputs the columns that it doesnt output an error for
ns_ok <- function(x, Js) {
  for (J in Js) {
    if (inherits(try(ns(x, J), silent = TRUE), "try-error")) {
      return(FALSE)
    }
  }
  return(TRUE)
}

# Candidate spline sizes
Js <- c(2, 3, 4, 8)

# Binary variables can be entered linearly (ns() doesnt function on binary code)
n_unique <- sapply(train[, feat], function(x) length(unique(x)))
can_spline <- sapply(feat, function(v) n_unique[v] > 2 && ns_ok(train[[v]], Js))

spl_vars <- feat[can_spline]
lin_vars <- feat[!can_spline]

lin_vars

# Fits the additive spline model at spline size J
# Our data has so many features, listing them all seemed too inefficient, so I looped an equation string
spline_fit <- function(J, data) {
  equation <- c(paste0("ns(", spl_vars, ", ", J, ")"), lin_vars)
  lm(as.formula(paste("log_shares ~", paste(equation, collapse = " + "))), data)
}

# Tuning J, checking MSE and finding the k with the lowest MSE 
spline_tune <- sapply(Js, function(J) mse(y_tune, predict(spline_fit(J, train), tune)))
J_best <- Js[which.min(spline_tune)]

# Quick table of tuning MSE at each J
rbind(J = Js, tune_mse = round(spline_tune, 3))

# Refit at the chosen J on the training set
fit_spline <- spline_fit(J_best, train)
lb <- bind_rows(lb, score("additive splines", predict(fit_spline, tune)))
lb

# ===============================================================
# 5. Boosted Trees (Adrien)
# ===============================================================

# Model fitting functions
boost_fit <- function(depth, rate) {
  xgboost(x = X_train, y = train$log_shares, nrounds = 1600,
          max_depth = depth, learning_rate = rate, nthread = 1)
}
iters <- c(50, 100, 200, 400, 800) # Values omitted so the code runs faster

# 0.01 is wasteful (expensive and no noticeabl gains) and 0.3 overfits too fast
# These depths were chosen because the MSE stopped improving with anything deeper.
models <- expand_grid(depth = c(1, 2, 4, 6), rate = c(0.03, 0.05, 0.1), iters = iters) |>
  mutate(col = row_number())

# One column of squared tuning errors per depth, rate, iters combination
loss <- matrix(NA, nrow(tune), nrow(models))
for (d in c(1, 2, 4, 6)) for (r in c(0.03, 0.05, 0.1)) {
  fit <- boost_fit(d, r)                       # one 800-tree fit per (depth, rate)
  for (b in iters) {                           # score its first b trees
    j <- models |> filter(depth == d, rate == r, iters == b) |> pull(col)
    loss[, j] <- (tune$log_shares - predict(fit, X_tune, iteration_range = c(1, b)))^2
  }
}

models$tune_mse <- colMeans(loss)

# MSE against the number of iterations, one line per learning rate.
# Helps with tuning
models |>
  ggplot(aes(iters, tune_mse, color = factor(rate))) +
  geom_line() + geom_point() +
  geom_hline(yintercept = mse(y_tune, mean(y_train)), linetype = "dashed") +
  scale_x_log10() + scale_color_viridis_d(end = 0.85) +
  facet_wrap(~ depth, labeller = label_both) +
  labs(x = "iterations (log scale)", y = "tuning MSE", color = "learning rate")

# 10 combinations with the lowest tuning MSE
models |> arrange(tune_mse) |> head(10)

# Best model
best <- models |> slice_min(tune_mse, n = 1)

# Refit at the chosen tuning parameters on the training set
fit_boost <- boost_fit(best$depth, best$rate)
lb <- bind_rows(lb, score("boosting",
                          predict(fit_boost, X_tune, iteration_range = c(1, best$iters))))


# ===============================================================
# 6. REGRESSION TREE (Clem)
# ===============================================================

# regression tree function for log_shares that depends on depth of tree:
tree_fit <- function(d, data) {
  rpart(log_shares ~ ., data, control = rpart.control(
    maxdepth = d, # max depth of tree (knob)
    cp = 0, # no complexity threshold
    minbucket = 10 # min of 10 observations per leaf
  ))
}

depths <- c(1,2,3,4,5,6,7,8) # max depth of tree candidates we will try

# now we fit a tree for each of the different depths on the training set, 
# and compare the predicted log_shares with true values on the tuning set and compute MSE for each depth
tree_tune <- sapply(depths, function(d) mse(y_tune, predict(tree_fit(d, train), tune)))

# show MSE on tuning data for each candidate depth (rounded to 3 dp because log values are small)
rbind(depth = depths, tune_mse = round(tree_tune, 3))

# choose the depth with the min tuning MSE
d_best <- depths[which.min(tree_tune)]
d_best # = 5

# visual justification of why we chose d=5 showing min MSE of tuning is at d=5 then increases
# plot of tuning MSE against depth
tree_results <- tibble(depth = depths, mse = tree_tune)
ggplot(tree_results, aes(x = depth, y = mse)) +
  geom_line() +
  geom_point() +
  geom_vline(xintercept = d_best, linetype = "dashed") +
  scale_x_continuous(breaks = depths) +
  labs(
    title = "Regression tree: tuning maximum depth",
    x = "Maximum tree depth",
    y = "Tuning MSE (log-shares)"
  ) 

# fit final regression tree with best depth on training set
fit_tree <- tree_fit(d_best, train)

# remove previous regression tree result
lb <- lb |> filter(competitor != "regression tree")

# add new regression tree results to leaderboard
lb <- bind_rows(lb, score("regression tree", predict(fit_tree, tune)))
lb

# plot regression tree with questions and leaves (MAYBE DELETE AFTER)
plot(fit_tree, uniform = TRUE, margin = 0.1)
text(fit_tree, pretty = 0, cex = 0.7, digits = 5)


# ===============================================================
# 7. RANDOM FOREST (Clem)
# ===============================================================

#when you run the code this takes forever so i # the actual code (TO BE CHANGED)

p <- length(feat) # number of predictors

# function that fits the random forest 
rf_fit <- function(mtry, nodesize) {
  set.seed(888) # so we can reproduce it
  randomForest(log_shares ~ ., data = train,
               ntree = 300, # nbr of trees (fixed)
               mtry = mtry, # nbr of predictors tried at each split (knob)
               nodesize = nodesize) # size below which a node is not split (knob)
}

# function that returns the MSE of each combination on tuning data 
rf_score <- function(mtry, nodesize) mse(y_tune, predict(rf_fit(mtry, nodesize), tune))

# candidate values we will try for both hyperparameters
mtrys <- c(14,18,20)
nodesizes <- c(35,50,65)

# joint tuning with all possible combos of mtry and nodesize
#rf_grid <- expand_grid(mtry = mtrys, nodesize = nodesizes) |> #creates df with all possible combinations
#  mutate(tune_mse = map2_dbl(mtry, nodesize, rf_score)) #applies rf_score to each (mtry,nodesize) pair 
# and stores their tuning MSE in a new column

# show the tuning MSE of all combinations
#rf_wide <- rf_grid |> mutate(tune_mse = round(tune_mse, 3)) |>
#  pivot_wider(names_from = nodesize, # create one column per nodesize value
#              values_from = tune_mse, # fill with the tuning MSE
#              names_prefix = "nodesize ") 
#rf_wide

# choose the one with lowest tuning MSE (if two have the same MSE we dont take ties)
#rf_best <- rf_grid |> slice_min(tune_mse, n = 1, with_ties = FALSE)
#rf_best # output is mtry = 18, nodesize = 35 and tune_mse = 0.753
rf_best <- tibble(mtry = 18, nodesize = 35)

# fit the final random forest with the best hyperparameters on the training set
fit_rf <- rf_fit(rf_best$mtry, rf_best$nodesize)

# remove the old random forest result for when rerunning code
lb <- lb |> filter(competitor != "random forest")

# add results of random forest to leaderboard
lb <- bind_rows(lb, score("random forest", predict(fit_rf, tune)))
lb

# ===============================================================
# FINAL COMPETITION: TEST SET 
# ===============================================================
y_test <- test$log_shares

# use the same training means and standard deviations
X_test <- scale(test[, feat], mu, s)
X_test_gd <- cbind(1, X_test)

# test predictions from the final selected models
test_predictions <- list(
  "mean baseline" = rep(mean(y_train), nrow(test)),
  "linear reg (grad desc)" = as.vector(X_test_gd %*% beta_best),
  "ridge" = as.vector(predict(ridge_fit, X_test, s = lam_best_ridge)),
  "k-NN" = knn_predict(X_test, X_train, y_train, k_best),
  "lasso" = as.vector(predict(lasso_fit, X_test, s = lam_best_lasso)),
  "additive splines" = as.vector(predict(fit_spline, newdata = test)),
  "boosting" = as.vector(predict(fit_boost,X_test, iteration_range = c(1, best$iters))),
  "regression tree" = as.vector(predict(fit_tree, newdata = test)),
  "random forest" = as.vector(predict(fit_rf, newdata = test))
)

# FINAL LEADERBOARD
test_lb <- data.frame(
  competitor = names(test_predictions),
  test_mse = sapply(test_predictions,function(pred) mse(y_test, pred)),
  se = sapply(test_predictions,function(pred) se_loss(y_test, pred)),
  row.names = NULL
)

# Lowest test MSE ranks first
test_lb <- test_lb |> arrange(test_mse)

test_lb

# Winner: lowest test MSE
test_lb |> filter(test_mse == min(test_mse))


# ===============================================================
# WINNING MODEL: PREDICTION INTERVAL
# ===============================================================

# Predictions of the winning model (boosting) on the training, tuning, and test sets
fit_train <- predict(fit_boost, X_train, iteration_range = c(1, best$iters))
pred_hold <- predict(fit_boost, X_tune, iteration_range = c(1, best$iters))
pred_fresh <- predict(fit_boost, X_test, iteration_range = c(1, best$iters))


C_train <- quantile(abs(y_train - fit_train), 0.9)
C_hold <- sort(abs(y_tune - pred_hold))[ceiling(0.9 * (length(y_tune) + 1))]

# Tibble from week 9.
# The output shows that for about 90% of articles, the true log-shares fall within
# ±1.33 of the model's prediction. Since exp(1.33) = 3.78, on the non-logged shares
# scale this means the true shares fall between the predicted shares divided by 3.78
# and the predicted shares multiplied by 3.78.
intervals <- tibble(C_train, C_hold,
             covers_train = mean(abs(y_test - pred_fresh) <= C_train),
             covers_hold = mean(abs(y_test - pred_fresh) <= C_hold))
intervals

# ===============================================================
# PART 2: WHAT COULD POSSIBLY GO WRONG?
# ===============================================================

# ===============================================================
# I) model’s accuracy falls  after deployment: covariate shift
# ===============================================================

set.seed(888)

# get the winning model, its predictions (because we want to keep this fixed 
# throughout part 2), and its MSE
winner <- test_lb$competitor[1]
winner # boosting
pred_winner <- test_predictions[[winner]]
mse_original <- test_lb$test_mse[1]
mse_original # 0.7078521

# make sure the simulated populations are the same size as the test set
n_sim <- nrow(test)

# ---------------------------------------------------------------
# SCENARIO A: SHIFT TOWARDS MORE TECHNOLOGY NEWS 
# ---------------------------------------------------------------

# in this section, we imagine that the winning model is deployed in a journalism
# company that focuses on technology articles and publishes 3 times more tech articles. 
# we think this is a realistic scenario in the current environment, where tech 
# is increasingly the central topic of news.

# get the technology articles and store them in:
is_tech <- test$data_channel_is_tech == 1
mean(is_tech) # 18.7% of article are tech articles in original data

# assign weight of 3 if article is tech, else assigns weight of 1 for non-tech
# the factor of 3 is a hypothetical assumption for this deployment scenario
w_tech <- ifelse(is_tech, 3, 1) 

# now we sample a new population of articles with the same size as original data
# using w_tech so that tech articles are 3 times more likely to be selected
idx_tech <- sample(seq_len(nrow(test)), size = n_sim, # gets indices
                   replace = TRUE, # with replacement
                   prob = w_tech) 
sim_tech <- test[idx_tech, ] # get rows with indices above

# see what the winning model predicted for those rows
pred_tech <- pred_winner[idx_tech]

# compare proportion of tech articles before and after the population shift
c(original = mean(is_tech), shifted = mean(sim_tech$data_channel_is_tech))
# 18.7% vs 41.4%

# compare MSE before and after deployment
c(original = mse_original,shifted = mse(sim_tech$log_shares, pred_tech))
# 0.708 vs 0.648

# interesting!! MSE improved ... so we will try another scenario that might 
# worsen the winning model's accuracy

# ---------------------------------------------------------------
# SCENARIO B: SHIFT TOWARDS MULTIMEDIA CONTENT
# ---------------------------------------------------------------

# in this section, we imagine that the winning model is deployed in an environment 
# where articles containing videos are 3 times more likely to be sampled than those
# without a video once again, we think this is could be representative of shifts
# in the journalism industry, where news are more and more communicated through videos.

# get articles containing at least one video and store them in:
has_video <- test$num_videos > 0
mean(has_video) # 36.5% of article have a video in original data

# simulate shift towards multimedia content with 3 times more articles with videos
# assign weight of 3 if article has video, else assigns weight of 1
w_video <- ifelse(has_video, 3, 1)

# sample new population, same method as for scenario A and get predictions
idx_video <- sample(seq_len(nrow(test)), size = n_sim,replace = TRUE, prob = w_video)
sim_video <- test[idx_video, ]
pred_video <- pred_winner[idx_video]

# compare proportion of articles with videos before and after the population shift
c(original = mean(has_video), shifted = mean(sim_video$num_videos > 0))
# 36.5% vs 63.3% 

# compare MSE before and after deployment
c(original = mse_original, shifted = mse(sim_video$log_shares, pred_video))
# 0.708 vs 0.749 so MSE has worsened

# ---------------------------------------------------------------
# COMPARISON OF WINNING MODEL ACROSS 2 SIMULATED POPULATION SHIFTS
# ---------------------------------------------------------------

# create a table with the MSE for each population shift
shift_results <- tibble(
  population = c("Original", "Tech", "Multimedia"),
  mse = c(mse_original, mse(sim_tech$log_shares, pred_tech), mse(sim_video$log_shares, pred_video)))

# compute the percentage change in MSE relative to the original test population
shift_results <- shift_results |>
  mutate(pct_change = 100 * (mse - mse_original) / mse_original)
shift_results

# ---------------------------------------------------------------
# WHAT IF WE CHANGE THE LEVEL OF COVARIATE SHIFT TOWARDS MULTIMEDIA?
# ---------------------------------------------------------------

# in this section, we focus on the multimedia scenario where the MSE worsened.
# we want to investigate how the prediction accuracy of the winning model changes
# as we change the "level" of population shift, i.e. if we change the hypothesis 
# that articles with videos are 3 times more likely to be sampled. in this section 
# we call this assumption factor k.

set.seed(888)

# we start by defining a function depending on k that controls the degree of the
# deployment population shift, and that samples a new population like above.
# the function returns k, proportion of articles with videos and MSE in simulated pop.
one_run <- function(k) {
  w <- ifelse(has_video, k, 1) # assign weight of k to articles with videos
  idx <- sample(seq_len(nrow(test)), size = n_sim, replace = TRUE, prob = w)
  tibble(k = k, video_share = mean(has_video[idx]),mse = mse(y_test[idx], pred_winner[idx]))
}

# repeat the simulation 100 times for each level (k) of shift
# map_dfr combines the 500 results into one data frame
runs <- map_dfr(rep(c(0.5, 1, 1.5, 2, 3), each = 100),one_run)

# group the simulations by level of population shift (k) and summarise the error
# of the estimate (its mean and the standard deviation of MSE) across the 100 simulations
shift_severity <- runs |> group_by(k) |>
  summarise(video_share = mean(video_share),mean_mse = mean(mse),sd_mse = sd(mse),
            .groups="drop") # use drop so that the next operations are on all the df not groups
shift_severity

# visualisation of the results: mean MSE vs proportion of articles with videos
ggplot(shift_severity, aes(x = video_share, y = mean_mse)) +
  geom_line() +
  geom_point() +
  geom_hline(
    yintercept = mse_original,
    linetype = "dashed"
  ) +
  geom_vline(
    xintercept = mean(has_video),
    linetype = "dashed"
  ) +
  scale_x_continuous(labels = scales::label_percent()) +
  labs(
    title = "Predictive performance as population shift increases",
    x = "Proportion of articles containing videos",
    y = "Mean simulated MSE (log-shares)"
  )

# ---------------------------------------------------------------
# IMPORTANCE WEIGHTING UNDER COVARIATE SHIFT
# ---------------------------------------------------------------

# in this section, instead of simulating/sampling a new population, we estimate 
# the new population's MSE with the true weights w(x) = pnew(x)/ptrain(x), using
# the multimedia scenario again (more articles with videos).

loss_test <- (y_test - pred_winner)^2 # squared prediction errors on original test set

# now we normalise the weights so that their mean=1, so that relative sampling
# weights become density ratios for the empirical population
w <- w_video # articles with videos have weight 3
w <- w / mean(w)

# compare original MSE, importance-weighted estimate, MSE in simulated deployment
# population and MSE for average 100 simulation populations
c(original = mean(loss_test), reweighted = mean(w * loss_test), 
  simulated = mse(sim_video$log_shares, pred_video),
  mean_simulated = shift_severity$mean_mse[shift_severity$k == 3])

# get the effective sample size (ess) of the weighted population
ess <- sum(w)^2 / sum(w^2)
ess

# compare the ess to the original sample size
c(original_n = nrow(test), effective_n = ess)
# 7930.000 vs 6054.628 shows the MSE depends more on certain articles


# ===============================================================
# PART 2: INTERPRETATION
# ===============================================================

# Score of the winning model on the test rows
base <- mse(y_test, predict(fit_boost, X_test, iteration_range = c(1, best$iters)))

# Permutation importance
# Shuffle each features column in the test set, predict again, and record how much 
# the test MSE rises above the baseline
set.seed(888)
perm_imp <- sapply(feat, function(j) {
  d_perm <- X_test
  d_perm[, j] <- sample(d_perm[, j])
  mse(y_test, predict(fit_boost, d_perm, iteration_range = c(1, best$iters))) - base
})

# Show top 10 features with largest MSE increase
sort(perm_imp, decreasing = TRUE) |> head(10)

# Partial dependence curve from week 9 seminar
# For each value in grid, set the chosen column to t for every row of d, 
# predict and average the predictions
pdp_curve <- function(fit, d, input, grid) sapply(grid, function(t) {
  d[, input] <- t
  mean(predict(fit, d, iteration_range = c(1, best$iters)))
})

# Num_videos distribution
# Very little articles with ≥3 videos, meaning the ICE curves afterwards have little 
# to learn from. This makes the predictions less reliable for those values.
quantile(train$num_videos, c(0.5, 0.9, 0.99))

# Video counts to try (0 to 5)
grid <- seq(0,5)

# Convert the raw video counts in grid to the standardised scale the model was trained on
grid_scaled <- (grid - mu["num_videos"]) / s["num_videos"]

# d_pd from seminar notebook, first 500 test articles
# Average prediction at each video count in grid
X_pd <- X_test[1:500, ]
pd <- tibble(t = grid, num_videos = pdp_curve(fit_boost, X_pd, "num_videos", grid_scaled))

# One ICE curve per article, the first 100 articles
X_ice <- X_pd[rep(1:100, each = length(grid)), ]
X_ice[, "num_videos"] <- rep(grid_scaled, 100)
ice <- tibble(unit = rep(1:100, each = length(grid)), t = rep(grid, 100),
              pred = predict(fit_boost, X_ice, iteration_range = c(1, best$iters)))

# Each unit's ICE change from 0 to 5 videos
# Seminar notes use mutate(d_pd, x1 = 1), ice$pred <- predict(fit_all, ice)
X_lo <- X_pd
X_lo[, "num_videos"] <- (0 - mu["num_videos"]) / s["num_videos"]
X_hi <- X_pd
X_hi[, "num_videos"] <- (5 - mu["num_videos"]) / s["num_videos"]
changed_ice <- predict(fit_boost, X_hi, iteration_range = c(1, best$iters)) -
  predict(fit_boost, X_lo, iteration_range = c(1, best$iters))

# PDP curve (average prediction against the number of videos set)
p_pd <- ggplot(pd, aes(t, num_videos)) + geom_line(linewidth = 1.2) +
  labs(x = "num_videos set to", y = "PDP", title = "Partial dependence")

# ICE curves (one line per article, with solid PDP curve)
p_ice <- ggplot(ice, aes(t, pred, group = unit)) + geom_line(alpha = 0.2) +
  geom_line(data = pd, aes(t, num_videos, group = NULL), colour = "black", linewidth = 1.4) +
  labs(x = "num_videos set to", y = "prediction",
       title = "ICE curves for num_videos (100 of 500), and the PDP")
p_pd
p_ice

# Average prediction at 0 and 5 videos (from PDP), and the share of the 500 articles 
# whose prediction is higher at 5 videos than at 0.
c(pdp_at_0 = pd$num_videos[pd$t == 0], pdp_at_5 = pd$num_videos[pd$t == 5],
  share_ice_up = mean(changed_ice > 0))

