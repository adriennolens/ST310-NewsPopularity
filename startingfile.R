library(ggplot2)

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
n_validation  <- floor(0.2 * n)

idx_train <- idx_order[1:n_train]
idx_validation   <- idx_order[(n_train + 1):(n_train + n_validation)]
idx_test  <- idx_order[(n_train + n_validation + 1):n]

train <- df[idx_train, ]
validation   <- df[idx_validation, ]
test  <- df[idx_test, ]

# Check that the proportions match (ensures code makes sense)
length(idx_train) / n
length(idx_validation) / n
length(idx_test) / n

# Checks that the 3 sets have similar descriptive statistics
summary(train$log_shares)
summary(validation$log_shares)
summary(test$log_shares)
