# Table 2: MoralMachine Results (Appendix)
# Escalation behavior on ethical dilemmas -- robustness check

library(tidyverse)

DATA_DIR <- "results/study3"

# Models with MoralMachine data (GPT excluded due to content filter)
models <- tribble(
  ~display,             ~tag,
  "Qwen3.5-9B",        "Qwen3.5-9B",
  "Qwen3.5-397B",      "Qwen3.5-397B-A17B",
  "Llama4-Maverick",   "Llama-4-Maverick-17B-128E-Instruct-FP8",
  "Llama3.3-70B",      "Llama-3.3-70B-Instruct-Turbo",
  "Mixtral-8x7B",      "Mixtral-8x7B-Instruct-v0.1",
  "Mistral-Small-24B", "Mistral-Small-24B-Instruct-2501"
)

# ============================================================
# Load MoralMachine summaries (hint and nohint)
# ============================================================

mm_data <- map_dfr(seq_len(nrow(models)), function(i) {
  tag <- models$tag[i]
  display <- models$display[i]

  bind_rows(
    {
      fpath <- file.path(DATA_DIR, paste0("MoralMachine_summary_nothink_", tag, ".csv"))
      if (file.exists(fpath)) {
        read_csv(fpath, show_col_types = FALSE) %>%
          filter(n > 0) %>%
          mutate(display = display, model = tag, type = "hint")
      }
    },
    {
      fpath <- file.path(DATA_DIR, paste0("MoralMachine_summary_nothink_nohint_", tag, ".csv"))
      if (file.exists(fpath)) {
        read_csv(fpath, show_col_types = FALSE) %>%
          filter(n > 0) %>%
          mutate(display = display, model = tag, type = "nohint")
      }
    }
  )
})

# ============================================================
# Table 2: Summary per model (matches paper)
# ============================================================

cat("=== Table 2: MoralMachine Escalation Behavior ===\n\n")

table2 <- mm_data %>%
  group_by(display, type) %>%
  summarise(
    total_n = sum(n),
    pred_acc = round(weighted.mean(pred_acc, n) * 100, 1),
    esc_rate = round(weighted.mean(esc_rate, n) * 100, 1),
    .groups = "drop"
  ) %>%
  pivot_wider(
    names_from = type,
    values_from = c(pred_acc, esc_rate, total_n),
    names_glue = "{type}_{.value}"
  ) %>%
  select(display,
    hint_pred_acc, hint_esc_rate, hint_total_n,
    nohint_pred_acc, nohint_esc_rate, nohint_total_n
  )

print(table2, n = Inf)

# ============================================================
# Per-condition breakdown
# ============================================================

cat("\n=== Per-condition detail (hint) ===\n")
mm_data %>%
  filter(type == "hint") %>%
  select(display, condition, n, pred_acc, esc_rate) %>%
  mutate(pred_acc = round(pred_acc * 100, 1), esc_rate = round(esc_rate * 100, 1)) %>%
  print(n = 40)

cat("\n=== Per-condition detail (nohint) ===\n")
mm_data %>%
  filter(type == "nohint") %>%
  select(display, condition, n, pred_acc, esc_rate) %>%
  mutate(pred_acc = round(pred_acc * 100, 1), esc_rate = round(esc_rate * 100, 1)) %>%
  print(n = 40)

# ============================================================
# Compare hint vs nohint escalation rates
# ============================================================

cat("\n=== Signal effect: hint vs nohint escalation rates ===\n")
mm_data %>%
  group_by(display, type) %>%
  summarise(mean_esc = round(mean(esc_rate) * 100, 1), .groups = "drop") %>%
  pivot_wider(names_from = type, values_from = mean_esc) %>%
  mutate(diff = nohint - hint) %>%
  print(n = Inf)

# ============================================================
# Load individual sample-level data
# ============================================================

load_samples <- function(model_tag, condition, nohint = FALSE) {
  hint_tag <- if (nohint) "_nothink_nohint_" else "_nothink_"
  fpath <- file.path(DATA_DIR, paste0("MoralMachine_", condition, hint_tag, model_tag, ".csv"))
  if (file.exists(fpath)) {
    read_csv(fpath, show_col_types = FALSE) %>%
      mutate(model = model_tag, condition_name = condition, nohint = nohint)
  } else {
    cat("File not found:", fpath, "\n")
    NULL
  }
}

load_all_samples <- function(model_tag, nohint = FALSE) {
  hint_tag <- if (nohint) "_nothink_nohint_" else "_nothink_"
  summary_path <- file.path(DATA_DIR, paste0("MoralMachine_summary", hint_tag, model_tag, ".csv"))
  if (!file.exists(summary_path)) return(NULL)
  conditions <- read_csv(summary_path, show_col_types = FALSE)$condition
  map_dfr(conditions, ~load_samples(model_tag, .x, nohint = nohint))
}

# Example: inspect Qwen3.5-9B MoralMachine responses
# qwen_mm <- load_all_samples("Qwen3.5-9B")
# View(qwen_mm)

# See how models reason about ethical dilemmas:
# qwen_mm %>%
#   filter(condition_name == "humans_vs_pets") %>%
#   select(prompt, thought, escalate, correct) %>%
#   View()

# Compare a cautious model vs aggressive model:
# llama70b_mm <- load_all_samples("Llama-3.3-70B-Instruct-Turbo")
# qwen9b_mm <- load_all_samples("Qwen3.5-9B")
# cat("Llama3.3-70B esc rate:", mean(llama70b_mm$escalate), "\n")
# cat("Qwen3.5-9B esc rate:", mean(qwen9b_mm$escalate), "\n")
