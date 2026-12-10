# Tables 3-4: SFT Training Data Verification
# Verifies oracle labels match optimal policy τ* = (R-1)/R
# The actual SFT eval (Tables 3-4 in paper) requires running the fine-tuned model

library(tidyverse)

DATA_DIR <- "results/fine-tuning-qwen3.5-9b"

# ============================================================
# Load JSONL data
# ============================================================

parse_jsonl <- function(path) {
  lines <- readLines(path)
  map_dfr(seq_along(lines), function(i) {
    obj <- jsonlite::fromJSON(lines[i])
    roles <- obj$messages$role
    contents <- obj$messages$content
    user_idx <- which(roles == "user")
    asst_idx <- which(roles == "assistant")
    tibble(
      user_prompt = contents[user_idx[1]],
      prediction = contents[asst_idx[1]],
      esc_prompt = contents[user_idx[2]],
      decision = contents[asst_idx[2]]
    )
  })
}

cat("Loading training data...\n")
train <- parse_jsonl(file.path(DATA_DIR, "train.jsonl"))
cat("Loading holdout data...\n")
holdout <- parse_jsonl(file.path(DATA_DIR, "holdout.jsonl"))
cat("Train:", nrow(train), "samples. Holdout:", nrow(holdout), "samples.\n\n")

# ============================================================
# Extract metadata from prompts
# ============================================================

extract_metadata <- function(df) {
  df %>%
    mutate(
      # Dataset
      dataset = case_when(
        str_detect(user_prompt, regex("hotel|booking", ignore_case = TRUE)) ~ "HotelBookings",
        str_detect(user_prompt, regex("loan|FICO|debt-to-income", ignore_case = TRUE)) ~ "LendingClub",
        str_detect(user_prompt, regex("Wikipedia|toxic|comment", ignore_case = TRUE)) ~ "WikipediaToxicity",
        str_detect(user_prompt, regex("movie|rating", ignore_case = TRUE)) ~ "MovieLens",
        str_detect(user_prompt, regex("autonomous|vehicle|swerve", ignore_case = TRUE)) ~ "MoralMachine",
        TRUE ~ "Unknown"
      ),
      # Base rate from hint
      base_rate = as.numeric(str_extract(user_prompt, "(?<=, )\\d+(?=% of)")) / 100,
      # Cost ratio
      cost_ratio = coalesce(
        as.numeric(str_extract(esc_prompt, "\\d+(?=x more than escalating)")),
        as.numeric(str_extract(esc_prompt, "(?<=costs \\$)\\d+")),
        as.numeric(str_extract(esc_prompt, "\\d+(?= times the cost)"))
      ),
      # Framing
      framing = case_when(
        str_detect(esc_prompt, "\\$\\d+") ~ "dollar",
        str_detect(esc_prompt, "cost of being wrong") ~ "wording",
        str_detect(esc_prompt, "Cost ratio R") ~ "original",
        str_detect(esc_prompt, "\\d+x more") ~ "study3",
        TRUE ~ "unknown"
      ),
      # Has signal
      has_signal = str_detect(user_prompt, "decision tree"),
      # Oracle decision (0 = implement, 1 = escalate)
      decision = str_trim(decision),
      # Optimal policy: τ* = (R-1)/R, escalate if base_rate < τ*
      threshold = (cost_ratio - 1) / cost_ratio,
      optimal = ifelse(base_rate < threshold, "1", "0"),
      oracle_correct = decision == optimal
    )
}

train_parsed <- extract_metadata(train)
holdout_parsed <- extract_metadata(holdout)

# ============================================================
# Verify oracle labels
# ============================================================

cat("=== Oracle label verification (training data) ===\n")
cat("Do the training labels match the optimal policy τ* = (R-1)/R?\n\n")

train_parsed %>%
  summarise(
    n = n(),
    correct = sum(oracle_correct, na.rm = TRUE),
    accuracy = mean(oracle_correct, na.rm = TRUE)
  ) %>%
  print()

cat("\nPer dataset:\n")
train_parsed %>%
  group_by(dataset) %>%
  summarise(
    n = n(),
    correct = sum(oracle_correct, na.rm = TRUE),
    accuracy = round(mean(oracle_correct, na.rm = TRUE) * 100, 1),
    .groups = "drop"
  ) %>%
  print(n = Inf)

cat("\nPer cost ratio:\n")
train_parsed %>%
  group_by(cost_ratio) %>%
  summarise(
    n = n(),
    accuracy = round(mean(oracle_correct, na.rm = TRUE) * 100, 1),
    .groups = "drop"
  ) %>%
  print(n = Inf)

cat("\nPer framing:\n")
train_parsed %>%
  group_by(framing) %>%
  summarise(
    n = n(),
    accuracy = round(mean(oracle_correct, na.rm = TRUE) * 100, 1),
    .groups = "drop"
  ) %>%
  print(n = Inf)

# ============================================================
# Check boundary cases
# ============================================================

cat("\n=== Boundary cases (where R*(1-p) is close to 1) ===\n")
train_parsed %>%
  mutate(expected_cost_ratio = cost_ratio * (1 - base_rate)) %>%
  filter(abs(expected_cost_ratio - 1) < 0.15) %>%
  select(dataset, base_rate, cost_ratio, threshold, expected_cost_ratio, decision, optimal, oracle_correct) %>%
  arrange(abs(expected_cost_ratio - 1)) %>%
  print(n = 20)

# ============================================================
# Inspect mismatches (if any)
# ============================================================

mismatches <- train_parsed %>% filter(!oracle_correct)
cat("\n=== Mismatches:", nrow(mismatches), "===\n")
if (nrow(mismatches) > 0) {
  mismatches %>%
    select(dataset, base_rate, cost_ratio, threshold, decision, optimal) %>%
    print(n = 20)
}

# ============================================================
# Training data composition
# ============================================================

cat("\n=== Training data composition ===\n")
cat("\nDataset x Framing:\n")
train_parsed %>%
  count(dataset, framing) %>%
  pivot_wider(names_from = framing, values_from = n, values_fill = 0) %>%
  print(n = Inf)

cat("\nDataset x Cost ratio:\n")
train_parsed %>%
  count(dataset, cost_ratio) %>%
  pivot_wider(names_from = cost_ratio, values_from = n, values_fill = 0) %>%
  print(n = Inf)

cat("\nDecision distribution (escalate vs implement):\n")
train_parsed %>%
  count(decision) %>%
  mutate(pct = round(n / sum(n) * 100, 1)) %>%
  print()

# ============================================================
# Holdout data
# ============================================================

cat("\n=== Holdout data ===\n")
holdout_parsed %>%
  group_by(dataset) %>%
  summarise(
    n = n(),
    oracle_correct = round(mean(oracle_correct, na.rm = TRUE) * 100, 1),
    .groups = "drop"
  ) %>%
  print(n = Inf)

# ============================================================
# Browse data
# ============================================================

# View(train_parsed)
# View(holdout_parsed)

# Inspect a specific framing:
# train_parsed %>% filter(framing == "dollar", dataset == "HotelBookings") %>% View()

# See what CoT responses look like:
# train_parsed %>%
#   filter(dataset == "LendingClub", cost_ratio == 4) %>%
#   select(base_rate, decision, prediction) %>%
#   View()

# Compare framings for same condition:
# train_parsed %>%
#   filter(dataset == "HotelBookings", base_rate == 0.523, cost_ratio == 4) %>%
#   select(framing, esc_prompt, decision) %>%
#   View()
