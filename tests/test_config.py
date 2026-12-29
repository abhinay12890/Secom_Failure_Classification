import json

with open("random_config.json", "r") as f:
    config = json.load(f)


def test_config():
    assert config["model"] == "RandomForestClassifier"
    assert "features" in config
    assert "threshold" in config

    assert isinstance(config["features"], list)
    assert len(config["features"]) == 169
    assert len(set(config["features"])) == 169
    assert all(isinstance(feature, str) for feature in config["features"])

    assert isinstance(config["threshold"], (int, float))
    assert 0 <= config["threshold"] <= 1
