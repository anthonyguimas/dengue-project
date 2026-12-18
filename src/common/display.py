SEPARATOR = "-" * 100


def section(title: str) -> None:
    print(f"\n{'=' * 20} {title} {'=' * 20}")


def show(label: str, value) -> None:
    print(SEPARATOR)
    print(f"{label}:")
    print(value)
