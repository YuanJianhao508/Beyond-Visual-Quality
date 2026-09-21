"""Check local asset links without a browser or network dependency."""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


def test_local_links_and_images():
    root = Path(__file__).resolve().parents[1] / "docs"
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.paths = []
            self.anchors = []
            self.ids = set()
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if "id" in attrs:
                self.ids.add(attrs["id"])
            if tag == "img":
                assert attrs.get("alt"), "images must have an accessible description"
            for key in ("src", "href"):
                value = attrs.get(key, "")
                if value.startswith("#") and len(value) > 1:
                    self.anchors.append(value[1:])
                elif value and not urlsplit(value).scheme and not value.startswith("#"):
                    self.paths.append(root / unquote(urlsplit(value).path))
    parser = Links()
    parser.feed((root / "index.html").read_text())
    assert all(path.is_file() for path in parser.paths)
    assert set(parser.anchors) <= parser.ids
