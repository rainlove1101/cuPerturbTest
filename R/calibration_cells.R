# SCEPTRE 21f9ea0 remaps indiv_nt_grna_idxs relative to all_nt_idxs when
# control_group = nt_cells (cellwise_qc_functs.R). Calibration then subsets
# both responses and covariates to all_nt_idxs (medium_level_functs_v2.R).
low_moi_cell_selection <- function(treatment_indices, all_nt_indices, calibration) {
  stopifnot(!anyDuplicated(treatment_indices), !anyDuplicated(all_nt_indices))
  if (calibration) {
    stopifnot(all(treatment_indices >= 1L & treatment_indices <= length(all_nt_indices)))
    selected <- all_nt_indices
    observed <- treatment_indices
  } else {
    stopifnot(!length(intersect(treatment_indices, all_nt_indices)))
    selected <- c(treatment_indices, all_nt_indices)
    observed <- seq_along(treatment_indices)
  }
  stopifnot(!anyDuplicated(selected))
  list(selected_cells = selected, observed_indices = observed)
}
