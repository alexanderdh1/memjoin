import memjoin


def test_package_exposes_a_version() -> None:
    assert memjoin.__version__.count(".") == 2  # equal to pyproject's: tests/plugin/test_packaging
