from campaignsense import synth


def test_generation_is_reproducible():
    a, ta = synth.generate(seed=11, n_days=30, n_ad_sets=4, n_anomalies=2)
    b, tb = synth.generate(seed=11, n_days=30, n_ad_sets=4, n_anomalies=2)
    assert a.equals(b)
    assert ta.anomalies == tb.anomalies


def test_anomalies_respect_history_and_count(generated):
    df, truth = generated
    assert len(truth.anomalies) == 4
    first_day = df["date"].min()
    assert all(a["start"] > first_day for a in truth.anomalies)


def test_true_importance_ranks_budget_last():
    imp = synth.true_driver_importance()
    assert list(imp)[0] == "audience"
    assert list(imp)[-1] == "budget"
    assert imp["budget"] == 0.0
