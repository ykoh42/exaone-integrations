"""Verify that translated headings keep each other's published fragment links."""

from collections import Counter
from html.parser import HTMLParser
from pathlib import Path


class Headings(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.headings: list[tuple[str, str, list[str]]] = []
        self.in_main = False
        self.aliases: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        element_id = attributes.get("id")
        if element_id:
            self.ids.append(element_id)
        if tag == "main":
            self.in_main = True
        if self.in_main and tag in {"h2", "h3"} and element_id:
            self.aliases = []
            self.headings.append((tag, element_id, self.aliases))
        elif self.aliases is not None and element_id:
            self.aliases.append(element_id)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"h2", "h3"}:
            self.aliases = None
        if tag == "main":
            self.in_main = False


def parse(path: Path) -> Headings:
    parser = Headings()
    parser.feed(path.read_text(encoding="utf-8"))
    duplicates = [
        element_id for element_id, count in Counter(parser.ids).items() if count > 1
    ]
    if duplicates:
        raise ValueError(f"{path}: duplicate IDs: {duplicates}")
    return parser


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "dist"
    pages = sorted(
        path
        for path in root.rglob("index.html")
        if "en" not in path.relative_to(root).parts
    )
    if not pages:
        raise ValueError(
            "No built pages found; build the site before checking headings"
        )
    total = 0
    for korean in pages:
        relative = korean.relative_to(root)
        english = root / "en" / relative
        if not english.is_file():
            raise ValueError(f"Missing English translation: {relative}")
        ko, en = parse(korean).headings, parse(english).headings
        if len(ko) != len(en):
            raise ValueError(f"Different heading counts: {relative}")
        for (ko_level, ko_id, ko_aliases), (en_level, en_id, en_aliases) in zip(
            ko, en, strict=True
        ):
            if ko_level != en_level:
                raise ValueError(
                    f"Different heading levels: {relative} #{ko_id} / #{en_id}"
                )
            if ko_id != en_id and (en_id not in ko_aliases or ko_id not in en_aliases):
                raise ValueError(
                    f"Missing translated anchors: {relative} #{ko_id} / #{en_id}"
                )
            total += 1
    print(f"Verified {total} translated heading pairs across {len(pages)} page pairs.")


if __name__ == "__main__":
    main()
