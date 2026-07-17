import json

with open("config.json","r") as f:
    config=json.load(f)

def test_config():

    assert "features" in config
    assert "threshold" in config

    assert isinstance(config["features"],list)
    assert len(config["features"])>0
    assert isinstance(config["threshold"],float)

    assert 0<=config["threshold"]<=1