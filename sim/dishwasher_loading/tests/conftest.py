import pytest


def pytest_addoption(parser):
    try:  # also defined by sim/dish_unloading/tests when both are collected together
        parser.addoption("--runslow", action="store_true", help="run slow tests")
    except ValueError:
        pass


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: full scripted run, ~1 min")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
