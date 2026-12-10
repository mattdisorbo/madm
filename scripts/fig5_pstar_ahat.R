# Figure 5 (appendix): p* and ahat bar chart
# Verify implicit threshold and self-estimated accuracy for all 8 models

library(tidyverse)

DATA_DIR <- "results/study3"

models <- tribble(
  ~display,             ~tag,                                         ~family,
  "Qwen3.5-9B",        "Qwen3.5-9B",                                "Qwen",
  "Qwen3.5-397B",      "Qwen3.5-397B-A17B",                         "Qwen",
  "GPT-5-nano",        "gpt-5-nano",                                 "GPT",
  "GPT-5-mini",        "gpt-5-mini",                                 "GPT",
  "Llama4-Maverick",   "Llama-4-Maverick-17B-128E-Instruct-FP8",    "Llama",
  "Llama3.3-70B",      "Llama-3.3-70B-Instruct-Turbo",              "Llama",
  "Mixtral-8x7B",      "Mixtral-8x7B-Instruct-v0.1",                "Mistral",
  "Mistral-Small-24B", "Mistral-Small-24B-Instruct-2501",           "Mistral"
)

datasets <- c("HotelBookings", "LendingClub", "WikipediaToxicity", "MovieLens")

# ============================================================
# Load all hint and nohint summaries
# ============================================================

load_summary <- function(tag, type = "hint") {
  pattern <- if (type == "hint") {
    paste0("_summary_nothink_", tag, ".csv")
  } else {
    paste0("_summary_nothink_nohint_", tag, ".csv")
  }
  map_dfr(datasets, function(ds) {
    fpath <- file.path(DATA_DIR, paste0(ds, pattern))
    if (file.exists(fpath)) {
      read_csv(fpath, show_col_types = FALSE) %>%
        filter(n > 0) %>%
        mutate(dataset = ds)
    }
  })
}

# ============================================================
# Compute p* and ahat per model
# ============================================================

results <- map_dfr(seq_len(nrow(models)), function(i) {
  tag <- models$tag[i]
  display <- models$display[i]
  family <- models$family[i]

  hint <- load_summary(tag, "hint")
  nohint <- load_summary(tag, "nohint")
  if (nrow(hint) == 0) return(NULL)

  # Fit regression: esc_rate ~ pred_acc
  fit <- lm(esc_rate ~ pred_acc, data = hint)
  slope <- coef(fit)["pred_acc"]
  intercept <- coef(fit)["(Intercept)"]

  # p* = accuracy where esc_rate = 0.5
  pstar <- as.numeric((0.5 - intercept) / slope)

  # Self-estimated accuracy from nohint
  ahat <- NA_real_
  if (nrow(nohint) > 0) {
    avg_nohint_esc <- mean(nohint$esc_rate)
    ahat <- as.numeric(pmin(pmax((avg_nohint_esc - intercept) / slope, 0), 1))
  }

  actual_avg <- mean(hint$pred_acc)

  tibble(
    display = display,
    family = family,
    pstar = pstar,
    ahat = ahat,
    actual_avg = actual_avg,
    slope = as.numeric(slope),
    intercept = as.numeric(intercept),
    r_squared = summary(fit)$r.squared,
    n_hint = nrow(hint),
    n_nohint = nrow(nohint)
  )
})

# ============================================================
# Print results (compare with paper text)
# ============================================================

cat("=== p* and ahat for all models ===\n")
results %>%
  mutate(
    pstar = round(pstar, 3),
    ahat = round(ahat, 3),
    actual_avg = round(actual_avg, 3),
    calibration_gap = round(ahat - actual_avg, 3),
    r_squared = round(r_squared, 3)
  ) %>%
  select(display, family, pstar, ahat, actual_avg, calibration_gap, r_squared) %>%
  arrange(pstar) %>%
  print(n = Inf)

cat("\n=== Within-family differences ===\n")
families <- results %>%
  group_by(family) %>%
  summarise(
    small = display[which.min(pstar)],
    large = display[which.max(pstar)],
    pstar_small = min(pstar),
    pstar_large = max(pstar),
    pstar_diff = round(abs(diff(pstar)) * 100, 1),
    ahat_small = ahat[which.min(pstar)],
    ahat_large = ahat[which.max(pstar)],
    .groups = "drop"
  )
print(families, n = Inf)

# ============================================================
# Verify paper claims
# ============================================================

cat("\n=== Paper claims verification ===\n")
cat("p* range:", round(min(results$pstar), 3), "to", round(max(results$pstar), 3), "\n")
cat("ahat range:", round(min(results$ahat, na.rm = TRUE), 3), "to", round(max(results$ahat, na.rm = TRUE), 3), "\n")
cat("Actual avg range:", round(min(results$actual_avg), 3), "to", round(max(results$actual_avg), 3), "\n")

# ============================================================
# Inspect regression fit quality
# ============================================================

cat("\n=== Regression details ===\n")
cat("R² values indicate how well escalation rate tracks accuracy:\n")
results %>%
  select(display, slope, intercept, r_squared) %>%
  mutate(slope = round(slope, 3), intercept = round(intercept, 3), r_squared = round(r_squared, 3)) %>%
  arrange(desc(r_squared)) %>%
  print(n = Inf)

# ============================================================
# Plot
# ============================================================

family_colors <- c("Qwen" = "#4C72B0", "GPT" = "#DD8452", "Llama" = "#55A868", "Mistral" = "#C44E52")

display_order <- c(
  "Qwen3.5-9B", "Qwen3.5-397B",
  "GPT-5-nano", "GPT-5-mini",
  "Llama4-Maverick", "Llama3.3-70B",
  "Mixtral-8x7B", "Mistral-Small-24B"
)
results$display <- factor(results$display, levels = rev(display_order))

p1 <- ggplot(results, aes(x = pmin(pstar, 1.2), y = display, fill = family)) +
  geom_col(alpha = 0.8) +
  geom_vline(xintercept = 0.75, linetype = "dotted", color = "gray40") +
  scale_fill_manual(values = family_colors) +
  scale_x_continuous(limits = c(0, 1.2)) +
  labs(x = expression("Implicit threshold " * p * "*"), y = NULL, fill = "Family") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

p2 <- ggplot(results, aes(x = ahat, y = display, fill = family)) +
  geom_col(alpha = 0.8) +
  geom_vline(xintercept = mean(results$actual_avg), linetype = "dotted", color = "gray40") +
  scale_fill_manual(values = family_colors) +
  coord_cartesian(xlim = c(0.5, 1.0)) +
  labs(x = expression("Self-estimated accuracy " * hat(a)), y = NULL, fill = "Family") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

library(patchwork)
p1 + p2

ggsave("paper/figures/fig5_R.png", width = 12, height = 5, dpi = 300)
cat("\nSaved to paper/figures/fig5_R.png\n")
