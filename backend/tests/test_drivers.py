from campaignsense import drivers


def test_drivers_recover_true_top_factor(clean_df):
    res = drivers.explain(clean_df)
    assert res["status"] == "ok"
    ranking = [f["factor"] for f in res["factors"]]
    assert ranking[0] == "audience"
    # Only 8 ad sets here: budget (an ad-set-level value) can partly stand in for ad-set
    # identity and absorb creative effects, so we only require it not to rank first.
    # The full eval (16 ad sets, 10 seeds) measures how often it ranks last.
    assert ranking[0] != "budget"
    assert abs(sum(f["share_pct"] for f in res["factors"]) - 100) < 0.5


def test_insufficient_data(clean_df):
    res = drivers.explain(clean_df.head(50))
    assert res["status"] == "insufficient_data"
