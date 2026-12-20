"""API integration tests: the platform must serve engine truth, never invented numbers.

Key checks: validation geometry matches neurowave.system.power_allocation; a live run's
BER/SER agree with direct engine computation on the same seed; SIC trace fields satisfy
the SIC identities; DL inspection reports the checkpoint's real parameter count;
experiments round-trip through the database; cached results are served verbatim.
"""
import numpy as np
import pytest

from neurowave.detection import SICDetector
from neurowave.evaluation.montecarlo import wilson_interval
from neurowave.scenarios import SCENARIOS
from neurowave.system import NomaDownlink, allocation_report, separability_alpha1

MAIN_CFG = {"m1": 64, "m2": 256, "alpha1": SCENARIOS["main"].config.alpha1,
            "total_power": 1.0, "var_h1": 1.0, "var_h2": 1.0, "fading": "rayleigh",
            "rician_k_db": 10.0, "frame_len": 1, "csi": "perfect", "n_pilots": 1, "label": ""}


def test_health_and_system_info(client):
    """Health probe and system-info capability contract."""
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"
    info = client.get("/api/system/info").json()
    assert info["supported"]["users"] == 2
    assert info["supported"]["square_qam_orders"] == [4, 16, 64, 256]
    assert any("two" in s for s in info["unsupported"])


def test_health_alias_and_time_endpoints(client):
    # Compatibility endpoints for local tooling that polls /health and /api/time.
    """Compatibility /health alias and /api/time payload shape."""
    assert client.get("/health").json()["status"] == "ok"
    t = client.get("/api/time")
    assert t.status_code == 200
    body = t.json()
    assert body["timezone"] == "UTC" and "T" in body["time"] and body["timestamp"] > 0


def test_scenarios_and_validation_geometry(client):
    """Scenario presets and validation geometry match the engine formulas."""
    scenarios = client.get("/api/scenarios").json()
    assert {s["key"] for s in scenarios} == {"main", "spec", "qpsk", "a090", "a095"}
    detail = client.get("/api/scenarios/main").json()
    assert detail["config"]["alpha1"] == pytest.approx(SCENARIOS["main"].config.alpha1)
    v = detail["validation"]
    assert v["allocation"]["sic_separable"] is True
    assert v["allocation"]["separability_alpha1"] == pytest.approx(separability_alpha1(64, 256))

    bad = client.post("/api/simulations/validate",
                      json={"config": {**MAIN_CFG, "alpha1": 0.8}}).json()
    codes = [w["code"] for w in bad["warnings"]]
    assert "sic_not_separable" in codes
    # and the engine agrees with the warning numbers
    rep = allocation_report(SCENARIOS["spec"].config)
    assert bad["allocation"]["sic_guard_margin"] == pytest.approx(rep["sic_guard_margin"])


def test_validate_rejects_nonsquare_order(client):
    """API validation rejects non-square QAM orders with 422."""
    r = client.post("/api/simulations/validate", json={"config": {**MAIN_CFG, "m1": 32}})
    assert r.status_code == 422


def test_live_run_matches_direct_engine(client):
    """Same seed/config through the API and through neurowave directly -> same BER/SER."""
    payload = {"config": MAIN_CFG, "snr_db": 30.0, "n_symbols": 20_000, "seed": 42,
               "detectors": ["sic", "joint_ml"], "sample_count": 500}
    r = client.post("/api/simulations/run", json=payload)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["provenance"].startswith("live run")
    assert out["field_classes"]["y1"] == "receiver_observable"
    assert out["field_classes"]["bits1"] == "simulation_diagnostic"

    # direct engine replication with the same seed must reproduce the SIC numbers
    cfg = SCENARIOS["main"].config
    batch = NomaDownlink(cfg).simulate(20_000, 30.0, np.random.default_rng(42))
    b1, _ = SICDetector(cfg).detect(batch.y1, batch.h1_est, batch.noise_var)
    expected_ber1 = float(np.mean(b1 != batch.bits1))
    got = out["detectors"]["sic"]["user1"]
    assert got["ber"] == pytest.approx(expected_ber1, abs=1e-12)
    assert got["bit_errors"] == int(np.count_nonzero(b1 != batch.bits1))
    lo, hi = wilson_interval(got["bit_errors"], got["trials_bits"])
    assert got["ber_ci95"] == [lo, hi]
    # sampled trace first point identical to batch[0]
    assert out["sample_indices"][0] == 0
    s1_0 = out["series"]["s1"][0]
    assert s1_0[0] == pytest.approx(batch.s1[0].real) and s1_0[1] == pytest.approx(batch.s1[0].imag)


def test_sic_trace_identities_in_payload(client):
    """API SIC trace payload satisfies the cancellation identity."""
    payload = {"config": MAIN_CFG, "snr_db": 40.0, "n_symbols": 4_000, "seed": 3,
               "detectors": ["sic"], "sample_count": 200}
    out = client.post("/api/simulations/run", json=payload).json()
    block = out["series"]["sic_rx2"]
    z = np.array([complex(re, im) for re, im in block["z"]])
    s1h = np.array([complex(re, im) for re, im in block["s1_hat"]])
    resid = np.array([complex(re, im) for re, im in block["residual"]])
    amp1 = float(np.sqrt(MAIN_CFG["alpha1"] * MAIN_CFG["total_power"]))
    assert np.allclose(resid, z - amp1 * s1h)


def test_dl_detector_requires_matching_config(client):
    """DL detector runs only under its trained configuration (422 otherwise)."""
    ok = {"config": MAIN_CFG, "snr_db": 30.0, "n_symbols": 2_000, "seed": 1,
          "detectors": ["dl:main/axisnet"], "sample_count": 100}
    r = client.post("/api/simulations/run", json=ok)
    assert r.status_code == 200, r.text
    bad_cfg = {**MAIN_CFG, "alpha1": 0.8}
    r2 = client.post("/api/simulations/run", json={**ok, "config": bad_cfg})
    assert r2.status_code == 422
    assert "incompatible" in r2.json()["detail"]["message"]


def test_model_registry_and_inspection(client):
    """Registry and loaded-checkpoint inspection report real parameters/layers."""
    models = client.get("/api/models").json()
    assert models, "expected registered checkpoints under models/"
    axis = next(m for m in models if m["id"] == "dl:main/axisnet")
    assert axis["n_params"] == 58551  # measured in results/p4_complexity.json
    detail = client.get("/api/models/main/axisnet").json()
    assert detail["n_params_total"] == 58551
    assert detail["macs_per_symbol"]["params"] == 58551
    assert any(l["type"] == "FourierEmbedding" for l in detail["layers"])
    assert detail["meta"]["test_metrics"]


def test_cached_results_served_verbatim(client):
    """Cached BER payloads are served identical to disk with provenance."""
    import json as _json
    from pathlib import Path
    on_disk = _json.loads(Path("results/p4_ber_main.json").read_text(encoding="utf-8"))
    payload = client.get("/api/results/ber/main").json()
    assert payload["result"] == on_disk
    assert payload["provenance"].startswith("cached")
    assert client.get("/api/results/ber/nope").status_code == 404


def test_experiment_crud_duplicate_run_report(client):
    """Experiment lifecycle: create, run, report, duplicate, archive, delete."""
    created = client.post("/api/experiments", json={
        "name": "Audit probe", "description": "created by tests_api",
        "config": MAIN_CFG, "seed": 7, "scenario_key": "main"}).json()
    exp_id = created["id"]
    try:
        assert created["status"] == "draft" and created["config"]["m1"] == 64
        run = client.post(f"/api/experiments/{exp_id}/run", json={
            "config": MAIN_CFG, "snr_db": 25.0, "n_symbols": 3_000, "seed": 7,
            "detectors": ["sic"], "sample_count": 50})
        assert run.status_code == 200, run.text
        assert run.json()["experiment"]["status"] == "completed"
        report = client.get(f"/api/experiments/{exp_id}/report.md")
        assert report.status_code == 200
        text = report.text
        assert "Audit probe" in text and "Measured results" in text and "SIC" in text
        dup = client.post(f"/api/experiments/{exp_id}/duplicate").json()
        assert dup["id"] != exp_id and "copy" in dup["name"]
        arch = client.post(f"/api/experiments/{exp_id}/archive").json()
        assert arch["status"] == "archived"
    finally:
        client.delete(f"/api/experiments/{exp_id}")
        for e in client.get("/api/experiments").json():
            if e["name"].startswith("Audit probe"):
                client.delete(f"/api/experiments/{e['id']}")
    assert all(e["id"] != exp_id for e in client.get("/api/experiments").json())


def test_sweep_job_lifecycle_and_cancel(client):
    """BER sweep job completes, exposes its result, and handles unknown ids."""
    job = client.post("/api/sweeps/ber", json={
        "config": MAIN_CFG, "snr_db": [20.0, 40.0], "detectors": ["sic"], "seed": 5,
        "min_errors": 50, "min_symbols": 20_000, "max_symbols": 20_000}).json()
    job_id = job["id"]
    import time
    deadline = time.time() + 120
    status = None
    while time.time() < deadline:
        status = client.get(f"/api/jobs/{job_id}").json()["status"]
        if status in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.5)
    assert status == "completed"
    result = client.get(f"/api/jobs/{job_id}/result").json()
    assert result["result"]["detectors"]["SIC"]["ber1"]
    # cancelling a finished job is a no-op view, unknown job is 404
    assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
    assert client.get("/api/jobs/does-not-exist").status_code == 404


def test_docs_content(client):
    """Learning-content index and item resolve with the expected maths."""
    idx = client.get("/api/docs/content").json()
    assert any(i["id"] == "sic" for i in idx)
    item = client.get("/api/docs/content/sic").json()
    assert "sqrt(alpha1*P)" in item["intermediate"] or "alpha1" in item["advanced"]
