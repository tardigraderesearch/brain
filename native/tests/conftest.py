"""Isolated GL contexts with deterministic cleanup, even after assertions fail."""
import gc
import os
import sys
from pathlib import Path

import moderngl
import pyglet
import pytest

# Pyglet creates a shadow window as soon as its window module is imported.
# Configure it before test collection on machines without a graphical session.
if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
    pyglet.options['headless'] = True

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def gl():
    ctx = moderngl.create_standalone_context(require=330, backend='egl')
    resources = []
    factories = {}
    for name in ('buffer', 'program', 'vertex_array', 'texture', 'renderbuffer', 'depth_renderbuffer', 'framebuffer', 'simple_framebuffer'):
        factory = getattr(ctx, name)
        factories[name] = factory
        def tracked(*args, _factory=factory, **kwargs):
            resource = _factory(*args, **kwargs)
            resources.append(resource)
            return resource
        setattr(ctx, name, tracked)
    try:
        # Context creation alone does not exercise driver buffer allocation.
        probe = ctx.buffer(reserve=36)
        try:
            probe.write(bytes(36))
            error = ctx.error
            if error != 'GL_NO_ERROR':
                pytest.fail(f'{ctx.info["GL_RENDERER"]}: VBO upload probe failed: {error}')
        finally:
            probe.release()
        yield ctx
    finally:
        try:
            for resource in reversed(resources):
                resource.release()
            resources.clear()
            gc.collect()
        finally:
            # Wrappers capture bound methods, forming ctx -> wrapper -> ctx
            # cycles. Remove them before releasing the native EGL context so
            # a later collection cannot retain an earlier test's context.
            for name in factories:
                delattr(ctx, name)
            factories.clear()
            ctx.release()
