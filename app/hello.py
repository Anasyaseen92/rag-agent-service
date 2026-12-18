def greet(name: str) -> str:
    """Return a greeting for ``name``.

    Leading and trailing whitespace is removed first.
    Raises ValueError if nothing is left after stripping.
    """
    cleaned_name = name.strip()
    if not cleaned_name:
        raise ValueError("name must not be empty")
    return f"Hello, {cleaned_name}!"
