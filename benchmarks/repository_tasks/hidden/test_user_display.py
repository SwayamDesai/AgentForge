from servicekit.api import serialize_user
from servicekit.models import User


def test_user_display_name_crosses_model_and_api_boundary() -> None:
    user = User(" Ada ", " Lovelace ")
    assert user.display_name == "Ada Lovelace"
    assert serialize_user(user) == {
        "first_name": " Ada ",
        "last_name": " Lovelace ",
        "display_name": "Ada Lovelace",
    }
