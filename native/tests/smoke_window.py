"""Optional headless desktop integration check, including pause/resume and input."""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pyglet
from pyglet.window import key, mouse
import brain_native

fixture = json.loads(Path(__file__).with_name('fixture_min.json').read_text())
calls = []
hud_calls = []
original_hud = brain_native.HUD.draw

def counted_hud(self, *args):
    global latest_hud
    latest_hud = self
    import time
    hud_calls.append(time.monotonic())
    return original_hud(self, *args)

brain_native.HUD.draw = counted_hud
from render import Renderer
original = Renderer.draw

def counted(self, *args, **kwargs):
    calls.append(args[0].rotation_time)
    return original(self, *args, **kwargs)

Renderer.draw = counted
failures = []

def checked(callback):
    def run(dt):
        try:
            callback()
        except Exception as exc:
            failures.append(exc)
            pyglet.app.exit()
    return run


def window():
    return next(iter(pyglet.app.windows))

with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
    source = Path(temporary) / 'live.json'
    source.write_text(json.dumps(fixture))
    counts = {}
    brain_native.HUD.ui_path = staticmethod(lambda: Path(temporary) / 'ui.json')
    def controls():
        w = window()
        w.dispatch_event('on_mouse_drag', 200, 200, 30, 10, mouse.LEFT, 0)
        w.dispatch_event('on_mouse_drag', 200, 200, 10, 10, mouse.RIGHT, 0)
        w.dispatch_event('on_mouse_scroll', 200, 200, 0, 1)
        w.dispatch_event('on_key_press', key.F, 0)
        w.dispatch_event('on_key_press', key.EQUAL, 0)
        assert json.loads((Path(temporary) / 'ui.json').read_text())['hud_font_size'] == 19
        w.dispatch_event('on_key_press', key.MINUS, 0)
        assert json.loads((Path(temporary) / 'ui.json').read_text())['hud_font_size'] == 18
        assert len(calls) > 0
        pyglet.image.get_buffer_manager().get_color_buffer().save(os.environ.get('BRAIN_SMOKE_SNAPSHOT', str(Path(temporary) / 'desktop.png')))
        fixture['unreal_test_running'] = True
        source.write_text(json.dumps(fixture))
    def stop_rotation():
        window().dispatch_event('on_key_press', key.SPACE, 0)
    def check_rotation():
        assert len(set(calls[-4:])) == 1, 'rotation continued after Space'
        window().dispatch_event('on_key_press', key.SPACE, 0)
        counts['before_unreal'] = len(calls)
    def enable_pause():
        assert len(calls) > counts['before_unreal'], 'default OFF stopped rendering'
        assert any('Unreal test running' == label.text for label, _ in latest_hud._labels)
        w = window()
        w.dispatch_event('on_mouse_press', 25 * (18/9), w.height - 88 * (18/9), mouse.LEFT, 0)
        assert brain_native.HUD().pause_during_unreal_tests
        counts['paused'] = len(calls)
    def resume():
        assert len(calls) == counts['paused'], 'drawing continued during Unreal pause'
        window().dispatch_event('on_key_press', key.U, 0)
        assert not brain_native.HUD().pause_during_unreal_tests
    def reenable():
        assert len(calls) > counts['paused'], 'OFF did not resume during Unreal test'
        window().dispatch_event('on_key_press', key.U, 0)
        counts['paused'] = len(calls)
    def end_unreal():
        assert len(calls) == counts['paused']
        fixture['unreal_test_running'] = False
        source.write_text(json.dumps(fixture))
    def minimize():
        assert len(calls) > counts['paused'], 'did not resume after Unreal pause'
        window().dispatch_event('on_hide')
        counts['hidden'] = len(calls)
    def restore():
        assert len(calls) == counts['hidden'], 'drawing continued while minimized'
        window().dispatch_event('on_show')
    def unfocus():
        counts['focused'] = len(calls)
        window().dispatch_event('on_deactivate')
    def refocus():
        assert 3 <= len(calls) - counts['focused'] <= 6
        window().dispatch_event('on_activate')
        counts['refocused'] = len(calls)
    def finish():
        assert 8 <= len(calls) - counts['refocused'] <= 11
        assert all(b - a >= .95 for a, b in zip(hud_calls[-3:], hud_calls[-2:]))
        window().close()
        pyglet.app.exit()
    for delay, callback in [(1, controls), (1.2, stop_rotation), (1.8, check_rotation), (3.2, enable_pause), (3.7, resume), (4.2, reenable), (4.7, end_unreal), (6.5, minimize), (7.5, restore), (8.5, unfocus), (9.5, refocus), (10.5, finish)]:
        pyglet.clock.schedule_once(checked(callback), delay)
    original_window = pyglet.window.Window
    def large_window(width, height, **kwargs):
        result = original_window(2560, 1440, **kwargs)
        result._enable_event_queue = False
        return result
    pyglet.window.Window = large_window
    brain_native.desktop(SimpleNamespace(url='', fixture=str(source)))
if failures:
    raise failures[0]
print('PASS: desktop drawing, camera input, Unreal pause/resume, minimize/restore, click/U pause toggle, saved preference, 10/5 fps focus cap, 1 Hz HUD')
