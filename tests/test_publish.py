import argparse

import pytest

from publish_hf import checkpoint_for_role, repo_for_role


def test_export_uses_sampler_checkpoint() -> None:
    state = {
        "redundancy_checkpoint": "tinker://run/weights/state",
        "redundancy_sampler_checkpoint": "tinker://run/sampler_weights/export",
    }
    assert (
        checkpoint_for_role(state, "redundancy")
        == "tinker://run/sampler_weights/export"
    )


def test_export_rejects_state_only_checkpoint() -> None:
    with pytest.raises(ValueError, match="sampler"):
        checkpoint_for_role(
            {"redundancy_checkpoint": "tinker://run/weights/state"}, "redundancy"
        )


def test_hugging_face_repo_defaults_are_role_specific() -> None:
    args = argparse.Namespace(
        namespace="researcher", redundancy_repo=None, decoder_repo=None
    )
    assert repo_for_role(args, "redundancy") == "researcher/redundancylm-redundancy-writer"
    assert repo_for_role(args, "decoder") == "researcher/redundancylm-decoder"
