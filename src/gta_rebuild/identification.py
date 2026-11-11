"""Record descriptive and confirmatory eligibility without loading gameplay outcomes."""

import json

from .common import ROOT


def review(evidence):
    missing = []
    for key in ("gameplay_rollout_verified", "mature_hourly_outcomes_available"):
        if evidence.get(key) is not True:
            missing.append(key)
    descriptive_ready = not missing
    if evidence.get("independent_pre_event_waves", 0) < 2:
        missing.append("two_independent_pre_event_waves")
    for key in ("platform_ownership_by_geography_verified", "residential_customer_crosswalk_verified",
                "pre_event_exposure_overlap_verified"):
        if evidence.get(key) is not True:
            missing.append(key)
    return {"descriptive_ready": descriptive_ready, "confirmatory_data_ready": not missing,
            "unmet_requirements": missing}


if __name__ == "__main__":
    config = json.loads((ROOT / "configs/evidence_status.json").read_text())
    result = {"evidence": config, **review(config), "actual_gameplay_outcomes_read": False}
    (ROOT / "audit/identification_status.json").write_text(json.dumps(result, indent=2) + "\n")
