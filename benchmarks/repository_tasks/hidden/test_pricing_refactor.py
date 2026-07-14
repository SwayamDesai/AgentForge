from decimal import Decimal

from servicekit.pricing import _apply_discount, calculate_total


def test_pricing_refactor_has_reusable_validated_helper() -> None:
    assert _apply_discount(Decimal("20"), Decimal("25")) == Decimal("15")
    assert calculate_total([], Decimal("10")) == Decimal("0.00")
    for invalid in (Decimal("-1"), Decimal("101")):
        try:
            calculate_total([Decimal("10")], invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid discount must be rejected")
