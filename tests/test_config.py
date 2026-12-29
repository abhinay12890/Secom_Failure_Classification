import json

with open("cat_config.json", "r") as f:
    config = json.load(f)


def test_config():
    assert "features" in config
    assert "tuned_threshold" in config

    assert isinstance(config["features"], list)
    assert len(config["features"]) == 169
    assert len(set(config["features"])) == 169
    assert all(isinstance(feature, str) for feature in config["features"])

    assert isinstance(config["tuned_threshold"], (int, float))
    assert 0 <= config["tuned_threshold"] <= 1
