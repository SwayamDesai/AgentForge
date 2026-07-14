import json

from servicekit.cli import main


def test_cli_json_mode(capsys) -> None:
    assert main(["--name", "Ada", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"message": "Hello, Ada!", "name": "Ada"}
