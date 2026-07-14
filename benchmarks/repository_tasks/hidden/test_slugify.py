from servicekit.text import slugify


def test_slugify_normalizes_punctuation_and_separators() -> None:
    assert slugify("  Hello,   Python_World!  ") == "hello-python-world"
    assert slugify("already---spaced") == "already-spaced"
    assert slugify("!!!") == ""
