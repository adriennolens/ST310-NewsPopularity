library(ggplot2)
library(dplyr)
library(tidyverse)
library(splines)
library(xgboost)
library(randomForest)
library(rpart) #for recursive partitioning 

# Setting working directory
getwd()
setwd(dir="/Users/peronal/Desktop/IMPORTANT DOCS/LSE/LSE_Code/ST310/ST310-NewsPopularity")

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
# CHECK THIS WORKS WITH ELLIE AND CLEM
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
# 1. Ordinary Least Squares
# ===============================================================

fit_plane <- lm(log_shares ~ ., train)

# ===============================================================
# 2. K-NN
# ===============================================================

# k-NN predictor: for each article in Xnew, find the k closest rows of Xtrain and average their outcomes
#knn_predict <- function(Xnew, Xtrain, ytrain, k) {
#  d2 <- outer(rowSums(Xnew^2), rowSums(Xtrain^2), "+") - 2 * Xnew %*% t(Xtrain)
#  apply(d2, 1, function(d) mean(ytrain[order(d)[1:k]]))
#}

# Candidate values of k neighbors to try (for tuning)
#ks <- c(1, 5, 10, 20, 50, 100, 200)

# Tuning k, checking MSE and finding the k with the lowest MSE
#knn_tune <- sapply(ks, function(k) mse(y_tune, knn_predict(X_tune, X_train, y_train, k)))
#k_best <- ks[which.min(knn_tune)]

# Quick table of tuning MSE at each k, can see it decrease and increase
#rbind(k = ks, tune_mse = round(knn_tune, 3))

lb <- bind_rows(
  score("the mean", rep(mean(y_train), nrow(tune))),
  score("least squares", predict(fit_plane, tune)),
  #score("k-NN", knn_predict(X_tune, X_train, y_train, k_best))
)

# ===============================================================
# 3. GAM (Adrien)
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
# 4. Boosted Trees (Adrien)
# ===============================================================

# Model fitting functions
boost_fit <- function(depth, rate) {
  xgboost(x = X_train, y = train$log_shares, nrounds = 800,
          max_depth = depth, learning_rate = rate, nthread = 1)
}
iters <- c(5, 10, 25, 50, 100, 200, 400, 800)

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
# 5. REGRESSION TREE (Clem)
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
# 6. RANDOM FOREST (Clem)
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
#rf_grid <- expand_grid(mtry = mtrys, nodesize = nodesizes) |>
#  mutate(tune_mse = map2_dbl(mtry, nodesize, rf_score))

# show the tuning MSE of all combinations
#rf_wide <- rf_grid |> mutate(tune_mse = round(tune_mse, 3)) |>
#  pivot_wider(names_from = nodesize, values_from = tune_mse, names_prefix = "nodesize ")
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




