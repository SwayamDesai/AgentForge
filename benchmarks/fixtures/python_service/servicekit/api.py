from servicekit.models import User


def serialize_user(user: User) -> dict[str, str]:
    return {"first_name": user.first_name, "last_name": user.last_name}
