import connect


def test_version():
    assert isinstance(connect.__version__, str)
