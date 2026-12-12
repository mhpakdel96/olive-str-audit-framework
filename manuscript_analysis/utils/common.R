# =============================================================================
# common.R - shared settings for all R scripts of the project
# Sourced at the top of every analysis script. Run scripts from the project root.
# =============================================================================

if (!dir.exists("config") || !dir.exists("scripts")) {
  stop("Run this script from the project root (the folder that contains config/ and scripts/).")
}

# Raw data version read by phase 1 (change here only; see docs/DATA_CHANGELOG.md)
RAW_DATA <- "data/raw/olive_fatty_acids_raw_v1.0.xlsx"

# Fatty acids measured by GC
FA_COLS <- c("C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "C18_3", "C20_0")

# Fatty acids used in statistical models.
# C18:3 is excluded (peak not quantified in 96% of samples, batch-dependent);
# C20:0 is reported descriptively only (zero in ~30% of samples).
FA_MODEL <- c("C16_0", "C16_1", "C18_0", "C18_1", "C18_2")

# QC: a sample "fits its genotype" when C16:0, C18:1 and C18:2 lie within the
# min-max range of that genotype's unflagged samples, widened by this fraction
# of the range on each side (docs/QC_RULES.md).
QC_RANGE_TOLERANCE <- 0.10

# QC rule R5 (outlying profile without zeros): robust z-score threshold and the
# minimum MAD per trait (avoids huge z-scores in genotypes with very similar samples)
QC_OUTLIER_Z  <- 5
QC_MAD_FLOOR  <- c(C16_0 = 0.5, C18_1 = 1.0, C18_2 = 0.7)

# Labels used in tables and figures
TRAIT_LABELS <- c(
  C16_0 = "Palmitic (C16:0, %)", C16_1 = "Palmitoleic (C16:1, %)",
  C18_0 = "Stearic (C18:0, %)",  C18_1 = "Oleic (C18:1, %)",
  C18_2 = "Linoleic (C18:2, %)", C18_3 = "Linolenic (C18:3, %)",
  C20_0 = "Arachidic (C20:0, %)", SFA = "SFA (%)", MUFA = "MUFA (%)",
  PUFA = "PUFA (%)", OL = "Oleic/Linoleic ratio", MUFA_PUFA = "MUFA/PUFA ratio",
  RI = "Ripening index")

# Persian harvest year -> Gregorian harvest year (harvests in autumn)
HARVEST_YEAR <- c(`1401` = 2022, `1402` = 2023, `1403` = 2024)

# Create an output folder for one analysis step with fixed sub-folders
make_step_dirs <- function(phase_dir, step_name) {
  base <- file.path("results", phase_dir, step_name)
  dirs <- file.path(base, c("tables", "figures", "qc"))
  for (d in dirs) dir.create(d, recursive = TRUE, showWarnings = FALSE)
  list(base = base, tables = dirs[1], figures = dirs[2], qc = dirs[3])
}

# Record R and package versions next to the results of each step
save_session_info <- function(dir) {
  writeLines(capture.output(sessionInfo()), file.path(dir, "sessionInfo.txt"))
}
