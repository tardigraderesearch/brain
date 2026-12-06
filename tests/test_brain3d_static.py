"""Static renderer stays self-contained and points to its companion script."""
from html.parser import HTMLParser
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for key in ('src', 'href'):
            if key in attrs:
                self.references.append(attrs[key])
        if tag == 'script':
            self.scripts.append(attrs.get('src', ''))


def test_brain3d_is_local():
    html = (ROOT / 'static/brain3d.html').read_text()
    refs = References()
    refs.feed(html)
    assert '/static/brain3d.js' in refs.scripts
    assert all(not re.match(r'^(?:[a-z]+:)?//', ref, re.I) for ref in refs.references)
    assert not re.search(r'https?://|@import', html, re.I)
    assert not re.search(r'url\(\s*[\'"]?(?:[a-z]+:)?//', html, re.I)
    assert (ROOT / 'static/brain3d.js').is_file()


if __name__ == '__main__':
    test_brain3d_is_local()
    print('brain3d static: passed')
