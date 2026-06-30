from django import template

register = template.Library()


@register.filter
def idr(value):
    """Format angka sebagai harga Rupiah dengan titik pemisah ribuan."""
    try:
        n = int(value)
    except (ValueError, TypeError):
        return value
    return f"{n:,}".replace(",", ".")
