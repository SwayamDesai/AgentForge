from decimal import Decimal


def calculate_total(prices: list[Decimal], discount_percent: Decimal) -> Decimal:
    subtotal = sum(prices, Decimal("0"))
    discount = subtotal * discount_percent / Decimal("100")
    return (subtotal - discount).quantize(Decimal("0.01"))
