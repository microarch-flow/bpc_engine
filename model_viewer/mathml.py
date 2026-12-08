"""Small presentation MathML builders for the offline model viewer.

Compose fragments with row(), sub(), etc. Plain strings passed as operands
are escaped identifiers; only the builders' own fragments are markup.
"""

from html import escape


class _Fragment(str):
    """A MathML fragment created by this module."""


def _leaf(tag, value, attributes=""):
    return _Fragment(f"<{tag}{attributes}>{escape(str(value))}</{tag}>")


def mi(value):
    return _leaf("mi", value)


def mn(value):
    return _leaf("mn", value)


def mo(value):
    return _leaf("mo", value)


def text(value):
    return _leaf("mtext", value)


def _operand(value):
    if isinstance(value, _Fragment):
        return value
    if isinstance(value, (int, float)):
        return mn(value)
    return mi(value)


def _wrap(tag, parts, attributes=""):
    children = "".join(_operand(part) for part in parts)
    return _Fragment(f"<{tag}{attributes}>{children}</{tag}>")


def row(*parts):
    return _wrap("mrow", parts)


def sub(base, script):
    return _wrap("msub", (base, script))


def sup(base, script):
    return _wrap("msup", (base, script))


def frac(numerator, denominator):
    return _wrap("mfrac", (numerator, denominator))


def sqrt(radicand):
    return _wrap("msqrt", (radicand,))


def _separated(parts, separator):
    return _Fragment(separator.join(_operand(part) for part in parts))


def product(*parts):
    """Conventional juxtaposition with an invisible times operator."""
    return _wrap("mrow", (_separated(parts, mo("⁢")),))


def indexed(symbol, *indices):
    return row(symbol, mo("["), _separated(indices, mo(",")), mo("]"))


def fn(name, *args):
    function = name if isinstance(name, _Fragment) else _leaf("mi", name, ' mathvariant="normal"')
    return row(function, mo("⁡"), mo("("), _separated(args, mo(",")), mo(")"))


def eq(lhs, rhs):
    return row(lhs, mo("="), rhs)


def sum_over(index, lower, upper, body):
    """A sum with inclusive lower/upper bounds and the given summand."""
    limits = _wrap("munderover", (mo("∑"), eq(index, lower), upper))
    return row(limits, body)


def math(*parts):
    return _wrap("math", parts, ' xmlns="http://www.w3.org/1998/Math/MathML" display="block"')


def equation(lhs, rhs):
    return math(eq(lhs, rhs))


def rms(input_id, output_id, gamma_id, width, eps_power=-6):
    """Per-token RMSNorm over the final axis; epsilon is 10**eps_power."""
    rt = sub("r", "t")
    square = sup(indexed(input_id, "t", "i"), 2)
    mean_square = product(frac(1, "D"), sum_over("i", 0, row("D", mo("−"), 1), square))
    power = row(mo("−"), abs(eps_power)) if eps_power < 0 else mn(eps_power)
    return "".join((
        equation(rt, frac(1, sqrt(row(mean_square, mo("+"), "ε")))),
        equation(indexed(output_id, "t", "j"), product(indexed(gamma_id, "j"), indexed(input_id, "t", "j"), rt)),
        math(eq("D", width), mo(","), eq("ε", sup(10, power))),
    ))
