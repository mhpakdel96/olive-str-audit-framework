# scripts/utils/theme_olive.R
# Sleek, publication-grade theme & palette for Horticulture Research

suppressPackageStartupMessages({
  library(ggplot2)
  library(grid)
})

# -------------------------------------------------------------------------
# 1. Smart Font Selection (Avoids wide DejaVu Sans fallback on Linux)
# -------------------------------------------------------------------------
get_best_pub_font <- function() {
  preferred <- c("Lato", "Inter", "IBM Plex Sans", "Source Sans 3",
                 "Roboto", "Liberation Sans", "Nimbus Sans", "TeX Gyre Heros", "Arial")
  avail <- character(0)
  if (nzchar(Sys.which("fc-list"))) {
    raw_fonts <- tryCatch(system("fc-list : family", intern = TRUE), error = function(e) character(0))
    avail <- unique(trimws(unlist(strsplit(raw_fonts, ","))))
  }
  hit <- preferred[preferred %in% avail]
  if (length(hit) > 0) return(hit[1])
  return("sans")
}

PUB_FONT <- get_best_pub_font()

# -------------------------------------------------------------------------
# 2. Core Palette (Muted Nordic Editorial)
# -------------------------------------------------------------------------
OLIVE_PAL <- c(
  teal       = "#2A7B76",  # C2 (High-oleic) / Genotype / Mari
  plum       = "#7A3E65",  # C1 (High-linoleic) / GWAS hit / Shengeh / Tree
  steel      = "#5C80BC",  # GxY / 150 DAF
  ochre      = "#D4A03E",  # GxStage / Reference cultivar highlight
  gray_light = "#E4E6E9",  # Residual / Neutral background
  gray_mid   = "#8C8C8C",  # Non-significant text / Secondary lines
  gray_dark  = "#3D3D3D",  # Panel points
  ink        = "#1D1F21"   # Main text / Axes
)

CLUSTER_COLORS <- c(
  "C2" = unname(OLIVE_PAL["teal"]),
  "C1" = unname(OLIVE_PAL["plum"])
)

VAR_COLORS <- c(
  "Genotype"          = unname(OLIVE_PAL["teal"]),
  "Genotype × Year"   = unname(OLIVE_PAL["steel"]),
  "Genotype × Stage"  = unname(OLIVE_PAL["ochre"]),
  "Tree"              = unname(OLIVE_PAL["plum"]),
  "Residual"          = unname(OLIVE_PAL["gray_light"])
)

DAF_COLORS <- c(
  "150" = unname(OLIVE_PAL["steel"]),
  "180" = unname(OLIVE_PAL["teal"])
)

# -------------------------------------------------------------------------
# 3. Diverging Color Scale
# -------------------------------------------------------------------------
scale_fill_olive_div <- function(name = "r", limits = c(-1, 1), ...) {
  scale_fill_gradient2(
    name     = name,
    low      = OLIVE_PAL["plum"],
    mid      = "#FFFFFF",
    high     = OLIVE_PAL["teal"],
    midpoint = 0,
    limits   = limits,
    oob      = scales::squish,
    ...
  )
}

# -------------------------------------------------------------------------
# 4. Calibrated Publication Theme
# -------------------------------------------------------------------------
theme_olive <- function(base_size = 7.5, base_family = PUB_FONT) {
  theme_bw(base_size = base_size, base_family = base_family) %+replace%
    theme(
      panel.background  = element_rect(fill = "#FFFFFF", colour = NA),
      panel.border      = element_rect(fill = NA, colour = "#333333", linewidth = 0.35),
      panel.grid.major  = element_blank(),
      panel.grid.minor  = element_blank(),

      strip.background  = element_rect(fill = "#F5F6F8", colour = "#333333", linewidth = 0.35),
      strip.text        = element_text(colour = OLIVE_PAL["ink"], face = "bold",
                                       size = rel(0.95), margin = margin(2.5, 4, 2.5, 4)),

      axis.title        = element_text(colour = OLIVE_PAL["ink"], face = "plain", size = rel(1.0)),
      axis.text         = element_text(colour = "#2B2B2B", size = rel(0.9)),
      axis.ticks        = element_line(colour = "#333333", linewidth = 0.3),
      axis.ticks.length = unit(2.0, "pt"),

      legend.background = element_rect(fill = "transparent", colour = NA),
      legend.key        = element_rect(fill = "transparent", colour = NA),
      legend.title      = element_text(colour = OLIVE_PAL["ink"], face = "bold", size = rel(0.92)),
      legend.text       = element_text(colour = "#2B2B2B", size = rel(0.88)),
      legend.key.size   = unit(7.5, "pt"),
      legend.spacing.x  = unit(3.5, "pt"),
      legend.margin     = margin(1, 2, 1, 2),

      plot.title        = element_text(colour = OLIVE_PAL["ink"], face = "bold",
                                       size = rel(1.05), hjust = 0, margin = margin(b = 3)),
      plot.subtitle     = element_text(colour = "#555555", size = rel(0.85),
                                       hjust = 0, margin = margin(b = 4)),
      plot.tag          = element_text(colour = OLIVE_PAL["ink"], face = "bold", size = 10),
      plot.margin       = margin(5, 6, 5, 6)
    )
}

# -------------------------------------------------------------------------
# 5. Helpers
# -------------------------------------------------------------------------
fix_cultivar_names <- function(x) {
  x <- as.character(x)
  x[x == "Shnenge"]  <- "Shengeh"
  x[x == "Chroniky"] <- "Koroneiki"
  x
}

save_pub_fig <- function(plot, filename_no_ext, out_dir,
                         width_mm = 175, height_mm = 90, dpi = 600) {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  pdf_path <- file.path(out_dir, paste0(filename_no_ext, ".pdf"))
  png_path <- file.path(out_dir, paste0(filename_no_ext, ".png"))

  pdf_dev <- if (capabilities("cairo")) cairo_pdf else "pdf"
  ggsave(pdf_path, plot = plot, width = width_mm, height = height_mm,
         units = "mm", device = pdf_dev)
  ggsave(png_path, plot = plot, width = width_mm, height = height_mm,
         units = "mm", dpi = dpi, bg = "white")
  message("Saved [font=", PUB_FONT, "]: ", pdf_path, " & .png")
}
