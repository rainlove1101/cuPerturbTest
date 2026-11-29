"""The simulation must retain the prespecified Bernoulli law for its observed arm."""
import importlib.util
from pathlib import Path

import pytest


@pytest.mark.parametrize("probability", ["1e-12", "0.999999999999"])
def test_empty_bernoulli_arm_is_explicit(probability):
    path = Path(__file__).resolve().parents[1]/"scripts/phase5/simulate_full_score.py"
    spec = importlib.util.spec_from_file_location("simulate_full_score", path)
    simulation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulation)
    design = dict(scenario="tiny", scenario_index="0", mode="high", n_cells="4",
                  prevalence=probability, donors="1", batch_confounding="0", dispersion="0.2",
                  dropout="0", log_effect="0", expected_null_valid="1", adjust_batch="1",
                  adjust_donor="1", assignment_model="correct")
    with pytest.raises(ValueError, match="tiny replicate 0: one observed arm is empty"):
        simulation.simulate_replicate(design, 0)
