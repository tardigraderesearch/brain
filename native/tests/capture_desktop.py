"""Capture the real desktop path (map + all panels) from a JSON snapshot.

    python native/tests/capture_desktop.py SNAPSHOT.json OUT.png [WIDTH HEIGHT [FONT]]

Uses a temporary preferences file; never touches ~/.config/brain/ui.json.
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    source, out = sys.argv[1], sys.argv[2]
    width, height = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1920, 1080)
    font = float(sys.argv[5]) if len(sys.argv) > 5 else 12.
    import pyglet
    import hud
    temporary = tempfile.mkdtemp()
    prefs = Path(temporary) / 'ui.json'
    prefs.write_text(json.dumps(dict(hud_font_size=font)))
    hud.HUD.ui_path = staticmethod(lambda: prefs)
    import brain_native
    original = pyglet.window.Window.__init__

    def sized(self, *args, **kwargs):
        args = (width, height) + args[2:]
        original(self, *args, **kwargs)
    pyglet.window.Window.__init__ = sized

    def shoot(dt):
        window = next(iter(pyglet.app.windows))
        pyglet.image.get_buffer_manager().get_color_buffer().save(out)
        print('saved', out, window.width, window.height, window.get_framebuffer_size())
        window.close()
    pyglet.clock.schedule_once(shoot, float(os.environ.get('CAPTURE_AFTER', '6')))
    brain_native.desktop(SimpleNamespace(url='', fixture=source))


if __name__ == '__main__':
    main()
