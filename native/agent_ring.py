"""Agent ring: spinning segmented ring around the galaxy with live waveforms,
still inner agent bubbles, and curved swaying umbilici."""
from dataclasses import dataclass, field
import math
import random
import zlib

import numpy as np
import hud

WAITING_STATES = frozenset({'idle', 'waiting', 'ready', 'quiet', 'lost', 'failed', 'finished', 'cancelled'})
IDLE_ALL_STATES = WAITING_STATES | frozenset({'done', 'dead'})
HOVER_ARC_BOOST = 0.55
HOVER_WAVE_BOOST = 0.45
HOVER_EASE_SECONDS = 0.28
WAVE_BUCKETS = 30
WAVE_BARS = 32
WAVE_BELL_SIGMA = 0.21
WAVE_EASE_RATE = 6.5
WAVE_RW_DURATION = 2.6
ACTIVE_TOOL_WINDOW_S = 6.0
THINK_GAIN_RISE_RATE = 2.4
THINK_GAIN_FALL_RATE = 3.2
THINK_MIN_GAIN_SCALE = 0.34
THINK_MAX_GAIN_SCALE = 1.00
BUBBLE_EASE_RATE = 6.5
UMBILICUS_PULSE_DURATION = 1.2
UMBILICUS_MAX_PULSES = 8
ROPE_SHUTTLE_DURATION = 1.4
ROPE_SHUTTLE_MAX = 10
CORD_SHUTTLE_DURATION = 2.4
CORD_SHUTTLE_MAX = 16
RING_TEMP_MIN = 0.0
RING_TEMP_MAX = 10.0
DEFAULT_RING_TEMP = 0.0
AGENTS_PER_TEMP_MIN = 1
AGENTS_PER_TEMP_MAX = 10
DEFAULT_AGENTS_PER_TEMP = 1
RING_TEMP_EASE_TAU = 1.8
WIGGLE_CURVE_KNEE = 5.0
WIGGLE_HIGH_TEMP_FLOOR = 0.25
WIGGLE_SPEED_MIN = 0.48
WIGGLE_SPEED_MAX = 4.20

THINKING_ACTION_PREFIXES = (
    'thinking', 'reasoning', 'generating', 'planning', 'pondering',
    'updating its plan', 'updating its task list', 'composing', 'responding',
)
COMPLETED_TOOL_PREFIXES = ('ran ', 'edited ', 'wrote ', 'finished ')
ACTIVE_TOOL_PREFIXES = (
    'tool running', 'reading ', 'editing ', 'writing ', 'running ',
    'searching ', 'using ', 'messaging ', 'starting ', 'stopping ',
    'started helper', 'delegated ',
)
LONG_RUNNING_TOOLS = frozenset({
    'bash', 'terminal', 'run_command', 'execute_command', 'shell',
    'shell_command', 'exec', 'exec_command', 'agent', 'task',
    'delegate_coding_task',
})


def classify_agent_phase(
    agent,
    *,
    epoch=None,
    recent_tool_age=None,
    unsettled_tool=False,
    token_rate=0.0,
    evidence_after_tool=False,
):
    """Classify an agent into 'idle', 'thinking', or 'working' from real collector signals.

    Priority:
      1. Idle/waiting/terminal state -> 'idle'.
      2. Explicit phase/state/thinking flags if supplied.
      3. Explicit thinking/planning vs 'tool running' action text.
      4. Active tool evidence (unsettled tool attempt or tool/read/write event <= ACTIVE_TOOL_WINDOW_S).
      5. Reasoning/generation evidence (growing output tokens or transcript/evidence advancing after tool).
      6. Stale tool fallback (long-running shell stays 'working'; fast file tool becomes 'thinking').
      7. Static snapshot fallback from action/last_tool (tool verb -> 'working', else 'thinking').
    """
    if not isinstance(agent, dict):
        return 'idle'
    status = str(agent.get('status') or '').strip().lower()
    state = str(agent.get('state') or '').strip().lower()
    if status == 'idle' or state in IDLE_ALL_STATES:
        return 'idle'

    phase = str(agent.get('phase') or '').strip().lower()
    if phase in ('thinking', 'reasoning', 'generating') or state == 'thinking' or agent.get('thinking') is True:
        return 'thinking'
    if phase in ('working', 'tool', 'executing') or agent.get('tool_running') is True:
        return 'working'
    if agent.get('thinking') is False and not phase:
        return 'working'

    action_low = str(agent.get('action') or '').strip().lower()
    if action_low and any(action_low.startswith(p) for p in THINKING_ACTION_PREFIXES):
        return 'thinking'
    if action_low.startswith('tool running'):
        return 'working'

    if unsettled_tool:
        return 'working'
    if recent_tool_age is not None and math.isfinite(recent_tool_age) and 0.0 <= recent_tool_age <= ACTIVE_TOOL_WINDOW_S:
        return 'working'

    if math.isfinite(token_rate) and token_rate > 0.0:
        return 'thinking'
    if evidence_after_tool:
        return 'thinking'

    last_tool_low = str(agent.get('last_tool') or '').rsplit('__', 1)[-1].strip().lower()
    if recent_tool_age is not None and math.isfinite(recent_tool_age) and recent_tool_age > ACTIVE_TOOL_WINDOW_S:
        if last_tool_low in LONG_RUNNING_TOOLS or action_low.startswith('running '):
            return 'working'
        return 'thinking'

    if action_low and any(action_low.startswith(p) for p in COMPLETED_TOOL_PREFIXES):
        return 'thinking'
    if action_low and any(action_low.startswith(p) for p in ACTIVE_TOOL_PREFIXES):
        return 'working'
    if last_tool_low and action_low:
        return 'working'
    return 'thinking'


def compute_thinking_gain_target(
    agent,
    *,
    token_rate=0.0,
    burst_tokens=0.0,
    thinking_elapsed=0.0,
    activity_density=0.0,
):
    """Map real thinking signals to a strictly monotonic, smoothly capped gain in [0.0, 1.0)."""
    if not isinstance(agent, dict):
        return 0.0
    score = 0.0

    raw_intensity = agent.get('thinking_intensity')
    if (
        isinstance(raw_intensity, (int, float))
        and not isinstance(raw_intensity, bool)
        and math.isfinite(raw_intensity)
        and raw_intensity > 0.0
    ):
        score += float(raw_intensity) * 1.4

    for key, scale in (('thinking_tokens', 180.0), ('reasoning_tokens', 180.0), ('thinking_chars', 720.0)):
        val = agent.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0:
            score += math.log1p(float(val) / scale) * 0.9

    tokens = agent.get('tokens')
    if isinstance(tokens, dict):
        out_tok = tokens.get('out')
        if isinstance(out_tok, (int, float)) and not isinstance(out_tok, bool) and math.isfinite(out_tok) and out_tok > 0.0:
            score += math.log1p(float(out_tok) / 600.0) * 0.35

    if math.isfinite(token_rate) and token_rate > 0.0:
        score += math.log1p(float(token_rate) / 18.0) * 1.1
    if math.isfinite(burst_tokens) and burst_tokens > 0.0:
        score += math.log1p(float(burst_tokens) / 150.0) * 0.75

    raw_sec = agent.get('thinking_seconds')
    dur = float(thinking_elapsed) if math.isfinite(thinking_elapsed) and thinking_elapsed > 0.0 else 0.0
    if isinstance(raw_sec, (int, float)) and not isinstance(raw_sec, bool) and math.isfinite(raw_sec) and raw_sec > 0.0:
        dur = max(dur, float(raw_sec))
    if dur > 0.0:
        score += math.log1p(dur / 6.0) * 0.65

    if math.isfinite(activity_density) and activity_density > 0.0:
        score += math.log1p(float(activity_density) * 2.0) * 0.45

    if score <= 0.0:
        return 0.0
    return float(score / (score + 1.8))


def clamp_ring_temp(value):
    """Clamp ring temperature to [0.0, 10.0], falling back to DEFAULT_RING_TEMP."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return float(DEFAULT_RING_TEMP)
    return float(max(RING_TEMP_MIN, min(RING_TEMP_MAX, value)))


def clamp_agents_per_temp(value):
    """Clamp Agents per temp (N) to integer [1, 10], falling back to DEFAULT_AGENTS_PER_TEMP."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return DEFAULT_AGENTS_PER_TEMP
    return max(AGENTS_PER_TEMP_MIN, min(AGENTS_PER_TEMP_MAX, int(round(value))))


def is_agent_active(agent, phase=None):
    """Return True if agent is currently thinking or working (matches v6 segmented bars)."""
    if phase is not None:
        return phase in ('thinking', 'working')
    return classify_agent_phase(agent) in ('thinking', 'working')


def count_active_agents(agents):
    """Count agents currently thinking or working (idle/waiting/terminal agents ignored)."""
    return sum(1 for a in (agents or ()) if is_agent_active(a))


def compute_target_ring_temp(active_agents, agents_per_temp=DEFAULT_AGENTS_PER_TEMP):
    """Compute live target ring temperature = min(10.0, active_agents / N)."""
    n = clamp_agents_per_temp(agents_per_temp)
    if isinstance(active_agents, bool) or not isinstance(active_agents, (int, float)) or not math.isfinite(active_agents):
        active = 0.0
    else:
        active = max(0.0, float(active_agents))
    return clamp_ring_temp(min(float(RING_TEMP_MAX), active / float(n)))


def _smoothstep(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def bell_envelope(u, sigma=WAVE_BELL_SIGMA):
    """Smooth endpoint-anchored Gaussian bell envelope: 1.0 at u=0.5, 0.0 at u=0 and u=1."""
    u_arr = np.asarray(u, dtype=float)
    s = max(1e-4, float(sigma))
    g_raw = np.exp(-0.5 * ((u_arr - 0.5) / s) ** 2)
    g_end = math.exp(-0.5 * (0.5 / s) ** 2)
    env = np.maximum(0.0, (g_raw - g_end) / max(1e-9, 1.0 - g_end))
    return env.astype('f4')


def wiggle_curve(temp):
    """Normalized [WIGGLE_HIGH_TEMP_FLOOR, 1.0] wiggle amplitude curve driven by ring temp.

    Higher temp -> less wiggle amplitude; lower temp -> more wiggle amplitude.
    Temp 0 gives a big, clearly visible lazy undulation; amplitude decreases
    monotonically as temp rises and eases softly into a tight, still-visible
    shimmering ripple at temp 10 (never flat).
    """
    t = clamp_ring_temp(temp)
    norm = float(RING_TEMP_MAX) / (float(RING_TEMP_MAX) + WIGGLE_CURVE_KNEE)
    eased = (t / (t + WIGGLE_CURVE_KNEE)) / norm
    return 1.0 - (1.0 - WIGGLE_HIGH_TEMP_FLOOR) * eased


def ring_wiggle_amplitude(temp, galaxy_radius):
    """World-space radial wiggle amplitude for the ring (big at temp 0, tight & visible at temp 10)."""
    g_r = min(max(0.0, float(galaxy_radius)), 5.0)
    max_amp = min(0.42, 0.34 + 0.022 * g_r)
    return max_amp * wiggle_curve(temp)


def rope_wiggle_speed(temp):
    """Live ring & sub-shuttle rope wave speed multiplier driven by ring temp (slow lazy at 0 -> fast shimmer at 10)."""
    tau = clamp_ring_temp(temp) / float(RING_TEMP_MAX)
    return WIGGLE_SPEED_MIN + (WIGGLE_SPEED_MAX - WIGGLE_SPEED_MIN) * (tau ** 1.15)


def ring_wiggle_speed(temp):
    """Live ring wave speed multiplier driven by ring temp (shared with sub-shuttle ropes)."""
    return rope_wiggle_speed(temp)


def rope_wiggle_amp_scale(temp):
    """Live sub-shuttle rope wiggle amplitude scale following the same curve as the ring."""
    return 2.0 * wiggle_curve(temp)


def _sample_polyline(pts, u):
    """Interpolate a 2D point at normalized parameter u in [0, 1] along an (N, 2) polyline."""
    n = len(pts)
    if n == 0:
        return np.zeros(2, dtype='f4')
    if n == 1:
        return np.asarray(pts[0], dtype='f4')
    uc = max(0.0, min(1.0, float(u)))
    f = uc * (n - 1)
    i0 = int(math.floor(f))
    i1 = min(n - 1, i0 + 1)
    frac = f - i0
    return ((1.0 - frac) * pts[i0] + frac * pts[i1]).astype('f4')


def _rope_shuttle_rows(pts, shuttles, base_rgb, alpha, now_time, mode='umbilicus', focus_t=0.0):
    """Build [wx, wz, r, g, b, a, size] smooth glowing shuttle beads riding a wiggly rope polyline."""
    if not shuttles or len(pts) < 2 or alpha <= 0.002:
        return []
    rows = []
    bead_rgb = np.minimum(1.0, np.asarray(base_rgb, dtype='f4') * 1.24 + 0.12)
    head_size = (12.0 if mode == 'umbilicus' else 10.5) * (1.0 + 0.16 * focus_t)
    for born, op in shuttles:
        age = now_time - born
        if not (0.0 <= age <= ROPE_SHUTTLE_DURATION):
            continue
        p = age / ROPE_SHUTTLE_DURATION
        env = math.sin(math.pi * p) ** 0.45 if 0.0 < p < 1.0 else 0.0
        if env <= 1e-4:
            continue
        if mode == 'lane':
            head_u = (1.0 - p) if op == 'read' else p
            dir_u = -1.0 if op == 'read' else 1.0
        else:
            head_u = p if op == 'read' else (1.0 - p)
            dir_u = 1.0 if op == 'read' else -1.0
        for trail_i in range(4):
            u_i = head_u - dir_u * (trail_i * 0.036)
            if u_i < 0.0 or u_i > 1.0:
                continue
            pos = _sample_polyline(pts, u_i)
            a_i = min(1.0, (0.95 if trail_i == 0 else 0.82 * (0.48 ** trail_i)) * env * alpha)
            sz_i = head_size * (1.0 - trail_i * 0.14)
            rows.append([
                float(pos[0]), float(pos[1]),
                float(bead_rgb[0]), float(bead_rgb[1]), float(bead_rgb[2]),
                float(a_i), float(sz_i),
            ])
    return rows


def _cord_shuttle_rows(pts, shuttles, base_rgb, alpha, now_time, focus_t=0.0, skin_cord=False, emphasis=1.0):
    """Build [wx, wz, r, g, b, a, size] smooth glowing round shuttle beads riding a live Cord-mode rope."""
    if not shuttles or len(pts) < 2 or alpha <= 0.002 or emphasis <= 0.002:
        return []
    rows = []
    bead_rgb = np.minimum(1.0, np.asarray(base_rgb, dtype='f4') * 1.22 + 0.10)
    head_size = (13.0 if skin_cord else 12.0) * (1.0 + 0.14 * focus_t)
    for born, op in shuttles:
        age = now_time - born
        if not (0.0 <= age <= CORD_SHUTTLE_DURATION):
            continue
        p = age / CORD_SHUTTLE_DURATION
        fade_in = min(1.0, (p + 0.08) / 0.16)
        fade_out = min(1.0, (1.0 - p) / 0.14)
        env = fade_in * fade_out
        if env <= 1e-4:
            continue
        # Lane/work cord runs p0 (agent bubble, u=0) -> p3 (file star, u=1).
        head_u = (1.0 - p) if op == 'read' else p
        dir_u = -1.0 if op == 'read' else 1.0
        for trail_i in range(4):
            u_i = head_u - dir_u * (trail_i * 0.032)
            if u_i < 0.0 or u_i > 1.0:
                continue
            pos = _sample_polyline(pts, u_i)
            a_i = min(1.0, (0.98 if trail_i == 0 else 0.88 * (0.48 ** trail_i)) * env * alpha * emphasis)
            sz_i = head_size * (1.0 - trail_i * 0.12)
            rows.append([
                float(pos[0]), float(pos[1]),
                float(bead_rgb[0]), float(bead_rgb[1]), float(bead_rgb[2]),
                float(a_i), float(sz_i),
            ])
    return rows


def _cord_sway(now_time, phase, amp, freq=1.85):
    """Shared gentle sinusoidal sway used by umbilici, lane cords, and the cord-style ring."""
    return math.sin(now_time * freq + phase) * amp


def _cord_pulse_boost(u, pulses, now_time, mode='umbilicus'):
    """Compute travelling Gaussian pulse envelope in [0, 1] along cord parameter `u`."""
    pulse_boost = np.zeros(len(u), dtype='f4')
    if not pulses:
        return pulse_boost
    for born, op in pulses:
        age = now_time - born
        if 0.0 <= age <= UMBILICUS_PULSE_DURATION:
            p = age / UMBILICUS_PULSE_DURATION
            env = math.sqrt(max(0.0, math.sin(math.pi * p)))
            if mode == 'ring':
                # Read ripples outward from the umbilicus junction (u=0.5) toward both ends;
                # write gathers inward from both ends toward u=0.5.
                if op == 'read':
                    centers = (0.5 + 0.5 * p, 0.5 - 0.5 * p)
                else:
                    centers = (0.5 * p, 1.0 - 0.5 * p)
                for center_u in centers:
                    bell = np.exp(-(((u - center_u) / 0.14) ** 2)).astype('f4') * env
                    pulse_boost = np.maximum(pulse_boost, bell)
            else:
                if mode == 'lane':
                    center_u = (1.0 - p) if op == 'read' else p
                else:
                    center_u = p if op == 'read' else (1.0 - p)
                bell = np.exp(-(((u - center_u) / 0.14) ** 2)).astype('f4') * env
                pulse_boost = np.maximum(pulse_boost, bell)
    return pulse_boost


def _cord_ribbon_chunks(pts, base_rgb, core_a, halo_a, core_hw, halo_hw, pulse_boost=None, whiten=0.58):
    """Build [halo, core] glowing cord ribbon chunks with shared umbilicus pulse whitening."""
    n = len(pts)
    rgb_arr = np.broadcast_to(np.asarray(base_rgb, dtype='f4'), (n, 3)).copy()
    if pulse_boost is not None and np.any(pulse_boost > 1e-4):
        rgb_arr = np.minimum(1.0, rgb_arr + (1.0 - rgb_arr) * (whiten * pulse_boost[:, None]))
    core_a_arr = np.broadcast_to(np.asarray(core_a, dtype='f4'), (n,))
    halo_a_arr = np.broadcast_to(np.asarray(halo_a, dtype='f4'), (n,))
    chunks = []
    if np.any(halo_a_arr > 1e-5):
        halo_cols = np.column_stack((rgb_arr, halo_a_arr)).astype('f4')
        chunks.append(_ribbon_quads(pts, halo_hw, halo_cols))
    core_cols = np.column_stack((rgb_arr, core_a_arr)).astype('f4')
    chunks.append(_ribbon_quads(pts, core_hw, core_cols))
    return chunks


def _agent_phase(aid):
    """Deterministic per-agent phase in [0, 2*pi) so agents don't pulse in lockstep."""
    crc = zlib.crc32(str(aid).encode('utf-8')) & 0xFFFFFFFF
    return (crc / 0x100000000) * (2.0 * math.pi)


def _shortest_angle_delta(target, current):
    return ((target - current + math.pi) % (2.0 * math.pi)) - math.pi


def _ribbon_quads(pts, half_widths, colors):
    """Build (6*M, 6) TRIANGLES vertices (wx, wz, r, g, b, a) for a smooth curved ribbon."""
    pts = np.asarray(pts, dtype='f4')
    n = len(pts)
    if n < 2:
        return np.empty((0, 6), dtype='f4')
    hw = np.broadcast_to(np.asarray(half_widths, dtype='f4'), (n,))
    cols = np.broadcast_to(np.asarray(colors, dtype='f4'), (n, 4))

    diffs = pts[1:] - pts[:-1]
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    seg_t = np.zeros_like(diffs)
    good = seg_len > 1e-6
    seg_t[good] = diffs[good] / seg_len[good, None]
    if not np.any(good):
        return np.empty((0, 6), dtype='f4')

    tangents = np.zeros_like(pts)
    tangents[0] = seg_t[0]
    tangents[-1] = seg_t[-1]
    if n > 2:
        tangents[1:-1] = seg_t[:-1] + seg_t[1:]
    t_len = np.hypot(tangents[:, 0], tangents[:, 1])
    bad = t_len <= 1e-6
    tangents[~bad] /= t_len[~bad, None]
    if np.any(bad):
        tangents[bad] = seg_t[np.minimum(np.flatnonzero(bad), len(seg_t) - 1)]

    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    left = pts + normals * hw[:, None]
    right = pts - normals * hw[:, None]

    v_l = np.column_stack((left, cols))
    v_r = np.column_stack((right, cols))
    p00, p10 = v_l[:-1], v_r[:-1]
    p11, p01 = v_r[1:], v_l[1:]
    return np.stack((p00, p10, p11, p00, p11, p01), axis=1).reshape(-1, 6).astype('f4')


def upright_arc_rotation_deg(theta_rad):
    """Pyglet clockwise rotation in [-90, 90] so arc text stays tangent and upright."""
    deg = (math.degrees(math.pi / 2 - theta_rad) + 180.0) % 360.0 - 180.0
    if deg > 90.0:
        deg -= 180.0
    elif deg < -90.0:
        deg += 180.0
    return deg


def ship_radius(galaxy_radius):
    return galaxy_radius + 0.55


def ring_radius(galaxy_radius):
    return galaxy_radius + 1.05


def label_radius(galaxy_radius):
    return galaxy_radius + 0.85


def wave_height(galaxy_radius):
    return max(0.42, min(0.95, galaxy_radius * 0.18))


def _strip_quads(pts_in, pts_out, c_in, c_out):
    """Build (6*(N-1), 6) TRIANGLES vertices for a continuous filled strip between two polylines."""
    pts_in = np.asarray(pts_in, dtype='f4')
    pts_out = np.asarray(pts_out, dtype='f4')
    n = len(pts_in)
    if n < 2 or len(pts_out) != n:
        return np.empty((0, 6), dtype='f4')
    c_in = np.broadcast_to(np.asarray(c_in, dtype='f4'), (n, 4))
    c_out = np.broadcast_to(np.asarray(c_out, dtype='f4'), (n, 4))
    v_in = np.column_stack((pts_in, c_in))
    v_out = np.column_stack((pts_out, c_out))
    p00, p10 = v_in[:-1], v_in[1:]
    p11, p01 = v_out[1:], v_out[:-1]
    return np.stack((p00, p10, p11, p00, p11, p01), axis=1).reshape(-1, 6).astype('f4')


def _arc_quads(a0, a1, r_in, r_out, c_in, c_out):
    """Build (6*K, 6) TRIANGLES vertices (wx, wz, r, g, b, a) for K annular quads."""
    a0 = np.asarray(a0, dtype='f4')
    a1 = np.asarray(a1, dtype='f4')
    r_in = np.broadcast_to(np.asarray(r_in, dtype='f4'), a0.shape)
    r_out = np.broadcast_to(np.asarray(r_out, dtype='f4'), a0.shape)
    c_in = np.broadcast_to(np.asarray(c_in, dtype='f4'), (len(a0), 4))
    c_out = np.broadcast_to(np.asarray(c_out, dtype='f4'), (len(a0), 4))

    cos0, sin0 = np.cos(a0), np.sin(a0)
    cos1, sin1 = np.cos(a1), np.sin(a1)
    p00 = np.column_stack((r_in * cos0, r_in * sin0, c_in))
    p10 = np.column_stack((r_in * cos1, r_in * sin1, c_in))
    p11 = np.column_stack((r_out * cos1, r_out * sin1, c_out))
    p01 = np.column_stack((r_out * cos0, r_out * sin0, c_out))
    return np.stack((p00, p10, p11, p00, p11, p01), axis=1).reshape(-1, 6).astype('f4')


def _disc_ring_quads(center_xz, r_in, r_out, c_in, c_out, sides=14):
    """Build (6*sides, 6) TRIANGLES vertices for a small glowing disc/ring around center_xz."""
    angles = np.linspace(0.0, 2.0 * math.pi, sides + 1, dtype='f4')
    a0, a1 = angles[:-1], angles[1:]
    quads = _arc_quads(a0, a1, r_in, r_out, c_in, c_out)
    quads[:, 0] += float(center_xz[0])
    quads[:, 1] += float(center_xz[1])
    return quads


def _radial_quad(angle, r_in, r_out, half_w, c_in, c_out):
    """Build a (6, 6) thin world-space quad along a radial ray."""
    ca, sa = math.cos(angle), math.sin(angle)
    px, pz = -sa * half_w, ca * half_w
    x0, z0 = r_in * ca, r_in * sa
    x1, z1 = r_out * ca, r_out * sa
    p00 = np.array([x0 - px, z0 - pz, *c_in], dtype='f4')
    p10 = np.array([x0 + px, z0 + pz, *c_in], dtype='f4')
    p11 = np.array([x1 + px, z1 + pz, *c_out], dtype='f4')
    p01 = np.array([x1 - px, z1 - pz, *c_out], dtype='f4')
    return np.stack((p00, p10, p11, p00, p11, p01), axis=0)


class RingSpin:
    """Temperature-driven continuous ring spin (0 = gentle umbilicus drift, 10 = erratic spin).

    Temperature scales turn size range, speed, pause frequency, direction reversals, and jerk
    continuously without a hard mode switch. When tamed (cursor over the ring), spin smoothly
    brakes to a full stop and stays still until released.
    """

    BRAKE_RATE = 12.0
    STOP_EPS = 0.004
    RESUME_SECONDS = 0.8

    def __init__(self, seed=None, temp=DEFAULT_RING_TEMP):
        self.rng = random.Random(seed)
        self._temp = clamp_ring_temp(temp)
        self._drift_dir = 1
        self._flow_clock = 0.0
        self._resume_elapsed = self.RESUME_SECONDS
        self.angle = 0.0
        self.velocity = 0.0
        self.direction = 1
        self.last_delta_deg = 0.0
        self.phase = 'turn'
        self.tamed = False
        self._start_angle = 0.0
        self._target_angle = 0.0
        self._duration = 1.0
        self._pause_duration = 0.0
        self._elapsed = 0.0
        self._start_turn()
        w_flow = (1.0 - self.tau) ** 2
        if w_flow > 0.0:
            self.velocity = w_flow * self._flow_velocity(0.0)

    @property
    def temp(self):
        return self._temp

    @temp.setter
    def temp(self, value):
        self._temp = clamp_ring_temp(value)

    @property
    def tau(self):
        return self._temp / float(RING_TEMP_MAX)

    def _flow_velocity(self, t):
        """Slow, smooth, constant-sign flowing drift with tiny organic breathing swell."""
        return self._drift_dir * (
            0.055
            + 0.015 * math.sin(t * 0.45)
            + 0.008 * math.sin(t * 0.19 + 1.1)
        )

    def _start_turn(self):
        tau = self.tau
        if tau >= 1.0 - 1e-9:
            self.direction = self.rng.choice((-1, 1))
        else:
            p_rev = 0.5 * tau
            self.direction = -self._drift_dir if (p_rev > 0.0 and self.rng.random() < p_rev) else self._drift_dir
        max_deg = 5.0 + 355.0 * (tau ** 1.4)
        deg = self.rng.uniform(5.0, max_deg)
        self.last_delta_deg = deg
        delta = self.direction * math.radians(deg)
        speed_scale = 0.15 + 0.85 * (tau ** 1.2)
        speed = self.rng.uniform(0.2, 1.1) * speed_scale  # slowed ~40%
        min_dur = 0.6 + 2.4 * (1.0 - tau)
        self._duration = max(min_dur, min(9.0, abs(delta) / max(1e-6, speed)))
        self._start_angle = self.angle
        self._target_angle = self.angle + delta
        self._elapsed = 0.0
        if tau >= 1.0 - 1e-9:
            self.velocity = 0.0
        self.phase = 'turn'

    def step(self, dt, enabled=True, tamed=False):
        if not enabled or not math.isfinite(dt) or dt <= 0.0:
            return self.angle
        rem = min(float(dt), 0.25)
        if tamed:
            if not self.tamed:
                self.tamed = True
                self.phase = 'tamed'
            if abs(self.velocity) > 0.0:
                decay = math.exp(-self.BRAKE_RATE * rem)
                self.angle += self.velocity * (1.0 - decay) / self.BRAKE_RATE
                self.velocity *= decay
                if abs(self.velocity) < self.STOP_EPS:
                    self.velocity = 0.0
            return self.angle
        if self.tamed:
            self.tamed = False
            self._resume_elapsed = 0.0
            self._start_turn()
        tau = self.tau
        w_flow = (1.0 - tau) ** 2
        w_erratic = tau ** 1.15
        while rem > 1e-12:
            if self.phase == 'turn':
                take = min(rem, max(0.0, self._duration - self._elapsed))
                u0 = min(1.0, self._elapsed / self._duration) if self._duration > 0.0 else 1.0
                self._elapsed += take
                rem -= take
                u1 = min(1.0, self._elapsed / self._duration) if self._duration > 0.0 else 1.0
                ease0 = u0 * u0 * u0 * (u0 * (u0 * 6.0 - 15.0) + 10.0)
                ease1 = u1 * u1 * u1 * (u1 * (u1 * 6.0 - 15.0) + 10.0)
                d_angle_turn = (self._target_angle - self._start_angle) * (ease1 - ease0)

                t_mid = self._flow_clock + 0.5 * take
                r_mid = min(self.RESUME_SECONDS, self._resume_elapsed + 0.5 * take)
                self._flow_clock += take
                self._resume_elapsed = min(self.RESUME_SECONDS, self._resume_elapsed + take)
                v_flow_mid = self._flow_velocity(t_mid) * _smoothstep(r_mid / self.RESUME_SECONDS)
                v_flow_end = self._flow_velocity(self._flow_clock) * _smoothstep(self._resume_elapsed / self.RESUME_SECONDS)

                if self._elapsed >= self._duration - 1e-12:
                    self.angle += w_flow * v_flow_mid * take + w_erratic * d_angle_turn
                    v_turn = 0.0
                    if tau >= 1.0 - 1e-9 or (tau > 0.0 and self.rng.random() < tau):
                        self.phase = 'pause'
                        self._pause_duration = self.rng.uniform(0.15, 1.4)
                        self._elapsed = 0.0
                    else:
                        self._start_turn()
                else:
                    self.angle += w_flow * v_flow_mid * take + w_erratic * d_angle_turn
                    dease_du = 30.0 * u1 * u1 * (1.0 - u1) * (1.0 - u1)
                    v_turn = (self._target_angle - self._start_angle) * dease_du / self._duration
                self.velocity = w_flow * v_flow_end + w_erratic * v_turn
            else:
                take = min(rem, max(0.0, self._pause_duration - self._elapsed))
                self._elapsed += take
                rem -= take
                t_mid = self._flow_clock + 0.5 * take
                r_mid = min(self.RESUME_SECONDS, self._resume_elapsed + 0.5 * take)
                self._flow_clock += take
                self._resume_elapsed = min(self.RESUME_SECONDS, self._resume_elapsed + take)
                v_flow_mid = self._flow_velocity(t_mid) * _smoothstep(r_mid / self.RESUME_SECONDS)
                v_flow_end = self._flow_velocity(self._flow_clock) * _smoothstep(self._resume_elapsed / self.RESUME_SECONDS)
                self.angle += w_flow * v_flow_mid * take
                self.velocity = w_flow * v_flow_end
                if self._elapsed >= self._pause_duration - 1e-12:
                    self._start_turn()
        return self.angle


@dataclass
class _RingEntry:
    agent: dict
    weight: float
    target_weight: float
    departing: bool = False
    hover_progress: float = 0.0
    hover: float = 0.0
    bubble_angle: float = 0.0
    target_bubble_angle: float = 0.0
    wave_heights: dict = field(default_factory=dict)
    wave_targets: dict = field(default_factory=dict)
    wave_peak: float = 1.0
    wave_target_peak: float = 1.0
    wave_step: float = 4.0
    wave_seeded: bool = False
    pulses: list = field(default_factory=list)
    rope_shuttles: list = field(default_factory=list)
    cord_shuttles: list = field(default_factory=list)
    rw_ripples: list = field(default_factory=list)
    phase: str = 'idle'
    thinking_gain: float = 0.0
    thinking_gain_target: float = 0.0
    thinking_elapsed: float = 0.0
    last_tokens_out: float | None = None
    last_tokens_clock: float | None = None
    token_rate: float = 0.0
    burst_tokens: float = 0.0
    last_tool_event_epoch: float | None = None
    last_tool_event_clock: float | None = None
    unsettled_tool: bool = False
    activity_density: float = 0.0


@dataclass
class RingSegment:
    aid: str
    agent: dict
    start_angle: float
    end_angle: float
    mid_angle: float
    span: float
    weight: float
    alpha: float
    departing: bool
    hover: float = 0.0
    bubble_angle: float = 0.0


class AgentRing:
    """Segmented ring around the galaxy with smooth arrival/departure re-splits,
    live animated waveforms, fixed still agent bubbles, and curved umbilici."""

    ship_radius = staticmethod(ship_radius)
    ring_radius = staticmethod(ring_radius)
    label_radius = staticmethod(label_radius)
    wave_height = staticmethod(wave_height)

    def __init__(self, seed=None, animate_initial=False, temp=None, agents_per_temp=DEFAULT_AGENTS_PER_TEMP):
        self._agents_per_temp = clamp_agents_per_temp(agents_per_temp)
        init_temp = float(DEFAULT_RING_TEMP) if temp is None else clamp_ring_temp(temp)
        self.spin = RingSpin(seed=seed, temp=init_temp)
        self._target_temp = init_temp
        self._entries = {}
        self._remembered_bubble_angles = {}
        self._initialized = False
        self.animate_initial = animate_initial
        self.revision = 0
        self._clock = 0.0
        self._rope_phase_bias = 0.0
        self._rope_last_time = None

    def _adjust_rope_phase_for_temp(self, old_temp, new_temp):
        if old_temp == new_temp or self._rope_last_time is None:
            return
        self._rope_phase_bias += self._rope_last_time * (
            rope_wiggle_speed(old_temp) - rope_wiggle_speed(new_temp)
        )

    def rope_wiggle_speed(self):
        """Current sub-shuttle rope wiggle speed multiplier driven by live ring temp."""
        return rope_wiggle_speed(self.temp)

    def rope_wiggle_amp_scale(self):
        """Current sub-shuttle rope wiggle amplitude scale driven by live ring temp."""
        return rope_wiggle_amp_scale(self.temp)

    def _rope_wiggle_time(self, now_time):
        t = float(now_time)
        self._rope_last_time = t
        return self._rope_phase_bias + t * self.rope_wiggle_speed()

    @property
    def temp(self):
        return self.spin.temp

    @temp.setter
    def temp(self, value):
        clamped = clamp_ring_temp(value)
        old_temp = self.spin.temp
        changed = (clamped != old_temp) or (clamped != self._target_temp)
        if clamped != old_temp:
            self._adjust_rope_phase_for_temp(old_temp, clamped)
        self.spin.temp = clamped
        self._target_temp = clamped
        if changed:
            self.revision += 1

    @property
    def target_temp(self):
        return self._target_temp

    @property
    def agents_per_temp(self):
        return self._agents_per_temp

    @agents_per_temp.setter
    def agents_per_temp(self, value):
        clamped = clamp_agents_per_temp(value)
        if clamped != self._agents_per_temp:
            self._agents_per_temp = clamped
            self._refresh_target_temp()
            self.revision += 1

    @property
    def active_agent_count(self):
        """Count of non-departing agents currently thinking or working."""
        return sum(
            1 for entry in self._entries.values()
            if not entry.departing and is_agent_active(entry.agent, phase=entry.phase)
        )

    def _refresh_target_temp(self):
        self._target_temp = compute_target_ring_temp(self.active_agent_count, self._agents_per_temp)
        return self._target_temp

    @property
    def cordness(self):
        """Continuous cord-like blend factor: 1.0 at temp 0 (umbilicus cord), 0.0 at temp 10."""
        return max(0.0, min(1.0, 1.0 - self.spin.tau))

    def ring_cord_radial_offset(self, angles, seg, galaxy_radius, now_time=0.0):
        """Temperature-scaled travelling circumferential waves and slack/sway for a ring segment.

        Lower temp -> big, slow, lazy undulation (still clearly visible at temp 0).
        Higher temp -> tighter amplitude, faster shimmering ripple (still visible at temp 10),
        bounded clear of inner bubbles, galaxy, and HUD.
        """
        angles_arr = np.asarray(angles, dtype=float)
        amp = ring_wiggle_amplitude(self.temp, galaxy_radius)
        if amp <= 1e-6:
            return np.zeros_like(angles_arr, dtype=float)
        phi = angles_arr - self.spin.angle
        phase = _agent_phase(seg.aid)
        w_time = self._rope_wiggle_time(now_time)
        travel = (
            0.55 * np.sin(3.0 * phi - w_time * 1.85)
            + 0.30 * np.sin(5.0 * phi + w_time * 1.15 + 0.7)
            + 0.15 * np.sin(2.0 * phi - w_time * 0.78 + 1.9)
        )
        arc = max(1e-6, seg.end_angle - seg.start_angle)
        u = np.clip((angles_arr - seg.start_angle) / arc, 0.0, 1.0)
        bow = np.sin(math.pi * u) ** 2
        span_scale = min(1.0, seg.span / 0.8)
        slack_wave = (
            0.28 * math.sin(phase)
            + 0.42 * _cord_sway(w_time, phase, 1.0, freq=1.85)
        ) * bow * span_scale
        hover_damp = 1.0 - 0.35 * max(0.0, min(1.0, seg.hover))
        raw = amp * hover_damp * (0.82 * travel + 0.25 * slack_wave)
        max_safe = min(0.42, max(0.28, (ring_radius(galaxy_radius) - ship_radius(galaxy_radius)) * 0.84))
        return np.clip(raw, -max_safe, max_safe)

    def ring_cord_points(self, seg, galaxy_radius, now_time=0.0, samples=None):
        """Sampled (N, 2) world-space polyline points along a ring segment's cord curve."""
        arc = max(0.0, seg.end_angle - seg.start_angle)
        if samples is None:
            samples = max(6, int(math.ceil(math.degrees(arc) / 2.5)))
        angles = np.linspace(seg.start_angle, seg.end_angle, samples + 1, dtype=float)
        r_pts = ring_radius(galaxy_radius) + self.ring_cord_radial_offset(angles, seg, galaxy_radius, now_time=now_time)
        return np.column_stack((r_pts * np.cos(angles), r_pts * np.sin(angles))).astype('f4')

    def _pick_free_bubble_angle(self, aid, occupied_angles):
        """Choose a stable free spot on the inner bubble circle without moving existing bubbles."""
        two_pi = 2.0 * math.pi
        occupied = sorted(a % two_pi for a in occupied_angles)
        remembered = self._remembered_bubble_angles.get(aid)
        if remembered is not None:
            cand = remembered % two_pi
            if not occupied:
                return cand
            min_sep = min(abs(_shortest_angle_delta(cand, a)) for a in occupied)
            min_clear = two_pi / max(6.0, len(occupied) * 2.0 + 2.0)
            if min_sep >= min_clear:
                return cand
        if not occupied:
            return math.pi / 2
        if len(occupied) == 1:
            return (occupied[0] + math.pi) % two_pi
        best_gap = -1.0
        best_mid = math.pi / 2
        n = len(occupied)
        for i in range(n):
            a0 = occupied[i]
            a1 = occupied[i + 1] if i + 1 < n else occupied[0] + two_pi
            gap = a1 - a0
            if gap > best_gap + 1e-9:
                best_gap = gap
                best_mid = (a0 + gap * 0.5) % two_pi
        return best_mid

    def _update_wave_targets(self, entry, agent):
        activity = agent.get('activity') or {}
        raw_values = activity.get('values') or []
        raw_step = activity.get('step', 4.0)
        try:
            step = max(0.25, float(raw_step)) if raw_step is not None else 4.0
        except (TypeError, ValueError):
            step = 4.0
        if not math.isfinite(step):
            step = 4.0
        start = activity.get('start')
        targets = {}
        if raw_values and isinstance(start, (int, float)) and math.isfinite(start):
            base_key = int(round(start / step))
            for idx, raw_v in enumerate(raw_values):
                try:
                    val = max(0.0, float(raw_v))
                except (TypeError, ValueError):
                    val = 0.0
                if not math.isfinite(val):
                    val = 0.0
                targets[base_key + idx] = val
        target_peak = max(1.0, max(targets.values(), default=0.0))
        entry.wave_step = step
        if not entry.wave_seeded:
            entry.wave_heights = dict(targets)
            entry.wave_targets = dict(targets)
            entry.wave_peak = target_peak
            entry.wave_target_peak = target_peak
            entry.wave_seeded = True
        else:
            entry.wave_targets = dict(targets)
            entry.wave_target_peak = target_peak
            for bk in targets:
                if bk not in entry.wave_heights:
                    entry.wave_heights[bk] = 0.0
            if targets:
                min_k, max_k = min(targets) - 12, max(targets) + 12
                for bk in [k for k in entry.wave_heights if k < min_k or k > max_k]:
                    del entry.wave_heights[bk]

    def _update_phase_and_gain(self, entry, agent, epoch=None, initial=False):
        """Update per-agent thinking/working/idle phase and smoothed thinking gain target."""
        # 1. Track output token delta & rate (Claude Code, Codex).
        tokens = agent.get('tokens')
        out_tok = None
        if isinstance(tokens, dict):
            raw_out = tokens.get('out')
            if isinstance(raw_out, (int, float)) and not isinstance(raw_out, bool) and math.isfinite(raw_out) and raw_out >= 0:
                out_tok = float(raw_out)
        if out_tok is not None:
            if entry.last_tokens_out is not None and out_tok > entry.last_tokens_out:
                delta = out_tok - entry.last_tokens_out
                dt_tok = max(0.5, self._clock - (entry.last_tokens_clock if entry.last_tokens_clock is not None else self._clock))
                inst_rate = delta / dt_tok
                entry.token_rate = 0.55 * entry.token_rate + 0.45 * inst_rate if entry.token_rate > 0.0 else inst_rate
                entry.burst_tokens += delta
            elif entry.last_tokens_out is not None and out_tok < entry.last_tokens_out:
                # New session or counter reset
                entry.burst_tokens = 0.0
                entry.token_rate = 0.0
            entry.last_tokens_out = out_tok
            entry.last_tokens_clock = self._clock

        # 2. Recent activity bucket density (last 4 buckets).
        activity = agent.get('activity') or {}
        vals = activity.get('values') or []
        tail_vals = []
        for raw_v in vals[-4:]:
            if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) and math.isfinite(raw_v) and raw_v > 0:
                tail_vals.append(float(raw_v))
        entry.activity_density = (sum(tail_vals) / max(1, len(vals[-4:]))) if tail_vals else 0.0

        # 3. Compute recent tool age and whether non-tool evidence updated after last tool call.
        recent_tool_age = None
        if epoch is not None and math.isfinite(epoch) and entry.last_tool_event_epoch is not None:
            recent_tool_age = max(0.0, float(epoch) - entry.last_tool_event_epoch)
        elif entry.last_tool_event_clock is not None:
            recent_tool_age = max(0.0, self._clock - entry.last_tool_event_clock)
        elif entry.rw_ripples:
            ages = [self._clock - born for born, _ in entry.rw_ripples if self._clock - born >= 0.0]
            if ages:
                recent_tool_age = min(ages)

        evidence_after_tool = False
        if entry.last_tool_event_epoch is not None:
            ev_candidates = [
                float(agent[k]) for k in ('last_evidence', 'transcript_mtime')
                if isinstance(agent.get(k), (int, float)) and not isinstance(agent.get(k), bool) and math.isfinite(agent[k])
            ]
            if ev_candidates and max(ev_candidates) > entry.last_tool_event_epoch + 1.0:
                evidence_after_tool = True

        new_phase = classify_agent_phase(
            agent,
            epoch=epoch,
            recent_tool_age=recent_tool_age,
            unsettled_tool=entry.unsettled_tool,
            token_rate=entry.token_rate,
            evidence_after_tool=evidence_after_tool,
        )
        if new_phase != 'thinking':
            entry.thinking_elapsed = 0.0
            entry.burst_tokens = 0.0
            entry.thinking_gain_target = 0.0
            if new_phase == 'idle':
                entry.token_rate = 0.0
                entry.unsettled_tool = False
        else:
            entry.thinking_gain_target = compute_thinking_gain_target(
                agent,
                token_rate=entry.token_rate,
                burst_tokens=entry.burst_tokens,
                thinking_elapsed=entry.thinking_elapsed,
                activity_density=entry.activity_density,
            )
        entry.phase = new_phase
        if initial:
            entry.thinking_gain = entry.thinking_gain_target

    def sync(self, agents, epoch=None):
        agents = [dict(a) for a in (agents or ())]
        if not self._initialized and not self.animate_initial:
            if not agents:
                self._refresh_target_temp()
                return
            ordered = [agent for agent, _depth in hud.ordered_agents(agents)]
            count = len(ordered)
            two_pi = 2.0 * math.pi
            for i, agent in enumerate(ordered):
                aid = agent['id']
                angle = (math.pi / 2 + two_pi * (i + 0.5) / count) % two_pi
                entry = _RingEntry(
                    agent=agent,
                    weight=1.0,
                    target_weight=1.0,
                    bubble_angle=angle,
                    target_bubble_angle=angle,
                )
                self._update_wave_targets(entry, agent)
                self._update_phase_and_gain(entry, agent, epoch=epoch, initial=True)
                self._entries[aid] = entry
                self._remembered_bubble_angles[aid] = angle
            self._initialized = True
            self._refresh_target_temp()
            self.revision += 1
            return

        self._initialized = True
        by_id = {a['id']: a for a in agents}
        for aid, entry in self._entries.items():
            if aid in by_id:
                entry.agent = by_id[aid]
                self._update_wave_targets(entry, by_id[aid])
                self._update_phase_and_gain(entry, by_id[aid], epoch=epoch, initial=False)
                if entry.departing:
                    entry.departing = False
                    entry.target_weight = 1.0
            elif not entry.departing:
                entry.departing = True
                entry.target_weight = 0.0

        new_agents = [a for a, _ in hud.ordered_agents(agents) if a['id'] not in self._entries]
        if new_agents:
            items = list(self._entries.items())
            occupied = [e.target_bubble_angle for _, e in items]
            for agent in new_agents:
                aid = agent['id']
                parent = agent.get('parent')
                angle = self._pick_free_bubble_angle(aid, occupied)
                occupied.append(angle)
                self._remembered_bubble_angles[aid] = angle
                entry = _RingEntry(
                    agent=agent,
                    weight=0.0,
                    target_weight=1.0,
                    bubble_angle=angle,
                    target_bubble_angle=angle,
                )
                self._update_wave_targets(entry, agent)
                self._update_phase_and_gain(entry, agent, epoch=epoch, initial=True)
                idx = next((i for i, (k, _) in enumerate(items) if k == parent), None)
                if idx is not None:
                    items.insert(idx + 1, (aid, entry))
                else:
                    items.append((aid, entry))
            self._entries = dict(items)
        self._refresh_target_temp()
        self.revision += 1

    def record_tool_event(self, aid, op='tool', event_epoch=None, now_time=None, unsettled=False):
        """Record a live tool/read/write event for `aid` so working vs thinking tracks real tool calls."""
        entry = self._entries.get(aid)
        if entry is None:
            return False
        t = self._clock if now_time is None else float(now_time)
        if not math.isfinite(t):
            return False
        if event_epoch is not None and math.isfinite(event_epoch):
            if entry.last_tool_event_epoch is None or float(event_epoch) >= entry.last_tool_event_epoch:
                entry.last_tool_event_epoch = float(event_epoch)
        entry.last_tool_event_clock = t
        entry.unsettled_tool = bool(unsettled)
        if entry.phase != 'idle' and (unsettled or (self._clock - t) <= ACTIVE_TOOL_WINDOW_S):
            entry.phase = 'working'
            entry.thinking_elapsed = 0.0
            entry.burst_tokens = 0.0
            entry.thinking_gain_target = 0.0
        self._refresh_target_temp()
        self.revision += 1
        return True

    def clear_unsettled_tool(self, aid):
        """Mark pending tool attempts settled when all results have landed."""
        entry = self._entries.get(aid)
        if entry is not None:
            entry.unsettled_tool = False

    def trigger_pulse(self, aid, op='read', now_time=None, stagger=0.0):
        """Launch a faint travelling pulse and cord shuttle along agent `aid`'s cords for a read/write."""
        entry = self._entries.get(aid)
        if entry is None:
            return False
        t = self._clock if now_time is None else float(now_time)
        if not math.isfinite(t):
            return False
        kind = 'write' if op == 'write' else 'read'
        entry.pulses = [
            (born, p_op) for born, p_op in entry.pulses
            if t - born <= UMBILICUS_PULSE_DURATION
        ]
        entry.pulses.append((t, kind))
        if len(entry.pulses) > UMBILICUS_MAX_PULSES:
            entry.pulses = entry.pulses[-UMBILICUS_MAX_PULSES:]
        entry.rope_shuttles = [
            (born, s_op) for born, s_op in entry.rope_shuttles
            if t - born <= ROPE_SHUTTLE_DURATION
        ]
        entry.rope_shuttles.append((t, kind))
        if len(entry.rope_shuttles) > ROPE_SHUTTLE_MAX:
            entry.rope_shuttles = entry.rope_shuttles[-ROPE_SHUTTLE_MAX:]
        launch_t = t + (float(stagger) if isinstance(stagger, (int, float)) and math.isfinite(stagger) and stagger > 0.0 else 0.0)
        entry.cord_shuttles = [
            (born, s_op) for born, s_op in entry.cord_shuttles
            if born > t or (t - born <= CORD_SHUTTLE_DURATION)
        ]
        entry.cord_shuttles.append((launch_t, kind))
        if len(entry.cord_shuttles) > CORD_SHUTTLE_MAX:
            entry.cord_shuttles = entry.cord_shuttles[-CORD_SHUTTLE_MAX:]
        entry.rw_ripples = [
            (born, p_op) for born, p_op in entry.rw_ripples
            if t - born <= WAVE_RW_DURATION
        ]
        entry.rw_ripples.append((t, kind))
        if len(entry.rw_ripples) > UMBILICUS_MAX_PULSES:
            entry.rw_ripples = entry.rw_ripples[-UMBILICUS_MAX_PULSES:]
        entry.last_tool_event_clock = t
        if entry.phase != 'idle':
            entry.phase = 'working'
            entry.thinking_elapsed = 0.0
            entry.burst_tokens = 0.0
            entry.thinking_gain_target = 0.0
        self._refresh_target_temp()
        self.revision += 1
        return True

    def step(self, dt, spin=True, hovered=None, tamed=None):
        if not math.isfinite(dt) or dt <= 0.0:
            return
        dt_c = min(float(dt), 0.25)
        self._clock += dt_c
        k = 1.0 - math.exp(-dt_c * 6.5)
        k_wave = 1.0 - math.exp(-dt_c * WAVE_EASE_RATE)
        k_bubble = 1.0 - math.exp(-dt_c * BUBBLE_EASE_RATE)
        hover_step = dt_c / HOVER_EASE_SECONDS
        active_hover = hovered if (hovered in self._entries and not self._entries[hovered].departing) else None
        is_tamed = bool(tamed) if tamed is not None else (active_hover is not None)
        changed = False
        for aid in list(self._entries):
            entry = self._entries[aid]
            diff = entry.target_weight - entry.weight
            if abs(diff) > 0.0:
                if abs(diff) < 0.002:
                    entry.weight = entry.target_weight
                else:
                    entry.weight += diff * k
                    if abs(entry.target_weight - entry.weight) < 0.002:
                        entry.weight = entry.target_weight
                changed = True
            b_diff = _shortest_angle_delta(entry.target_bubble_angle, entry.bubble_angle)
            if abs(b_diff) > 1e-4:
                entry.bubble_angle = (entry.bubble_angle + b_diff * k_bubble) % (2.0 * math.pi)
                if abs(_shortest_angle_delta(entry.target_bubble_angle, entry.bubble_angle)) < 1e-4:
                    entry.bubble_angle = entry.target_bubble_angle
                changed = True
            elif b_diff != 0.0:
                entry.bubble_angle = entry.target_bubble_angle
            target_p = 1.0 if aid == active_hover else 0.0
            if entry.hover_progress != target_p:
                if target_p > entry.hover_progress:
                    entry.hover_progress = min(1.0, entry.hover_progress + hover_step)
                else:
                    entry.hover_progress = max(0.0, entry.hover_progress - hover_step)
                entry.hover = _smoothstep(entry.hover_progress)
                changed = True
            for bk in list(entry.wave_heights):
                tgt = entry.wave_targets.get(bk, 0.0)
                wdiff = tgt - entry.wave_heights[bk]
                if abs(wdiff) > 1e-4:
                    entry.wave_heights[bk] += wdiff * k_wave
                    if abs(tgt - entry.wave_heights[bk]) < 1e-4:
                        entry.wave_heights[bk] = tgt
                    changed = True
                elif wdiff != 0.0:
                    entry.wave_heights[bk] = tgt
                if bk not in entry.wave_targets and entry.wave_heights[bk] == 0.0:
                    del entry.wave_heights[bk]
            pdiff = entry.wave_target_peak - entry.wave_peak
            if abs(pdiff) > 1e-4:
                entry.wave_peak += pdiff * k_wave
                if abs(entry.wave_target_peak - entry.wave_peak) < 1e-4:
                    entry.wave_peak = entry.wave_target_peak
                changed = True
            elif pdiff != 0.0:
                entry.wave_peak = entry.wave_target_peak
            if entry.pulses:
                kept = [
                    (born, p_op) for born, p_op in entry.pulses
                    if self._clock - born <= UMBILICUS_PULSE_DURATION
                ]
                if len(kept) != len(entry.pulses):
                    entry.pulses = kept
                    changed = True
            if entry.rope_shuttles:
                kept_rs = [
                    (born, s_op) for born, s_op in entry.rope_shuttles
                    if born > self._clock or (self._clock - born <= ROPE_SHUTTLE_DURATION)
                ]
                if len(kept_rs) != len(entry.rope_shuttles):
                    entry.rope_shuttles = kept_rs
                    changed = True
            if entry.cord_shuttles:
                kept_cs = [
                    (born, s_op) for born, s_op in entry.cord_shuttles
                    if born > self._clock or (self._clock - born <= CORD_SHUTTLE_DURATION)
                ]
                if len(kept_cs) != len(entry.cord_shuttles):
                    entry.cord_shuttles = kept_cs
                    changed = True
            if entry.rw_ripples:
                kept_rw = [
                    (born, p_op) for born, p_op in entry.rw_ripples
                    if self._clock - born <= WAVE_RW_DURATION
                ]
                if len(kept_rw) != len(entry.rw_ripples):
                    entry.rw_ripples = kept_rw
                    changed = True
            if entry.phase == 'thinking':
                entry.thinking_elapsed += dt_c
                if entry.token_rate > 0.0:
                    entry.token_rate *= math.exp(-dt_c / 4.5)
                    if entry.token_rate < 1e-4:
                        entry.token_rate = 0.0
                entry.thinking_gain_target = compute_thinking_gain_target(
                    entry.agent,
                    token_rate=entry.token_rate,
                    burst_tokens=entry.burst_tokens,
                    thinking_elapsed=entry.thinking_elapsed,
                    activity_density=entry.activity_density,
                )
            gdiff = entry.thinking_gain_target - entry.thinking_gain
            if abs(gdiff) > 1e-4:
                g_rate = THINK_GAIN_RISE_RATE if gdiff > 0.0 else THINK_GAIN_FALL_RATE
                entry.thinking_gain += gdiff * (1.0 - math.exp(-dt_c * g_rate))
                if abs(entry.thinking_gain_target - entry.thinking_gain) < 1e-4:
                    entry.thinking_gain = entry.thinking_gain_target
                changed = True
            elif gdiff != 0.0:
                entry.thinking_gain = entry.thinking_gain_target
            if entry.departing and entry.weight <= 0.002:
                del self._entries[aid]
                changed = True
        tdiff = self._target_temp - self.spin.temp
        if abs(tdiff) > 1e-4:
            k_temp = 1.0 - math.exp(-dt_c / RING_TEMP_EASE_TAU)
            old_temp = self.spin.temp
            new_temp = old_temp + tdiff * k_temp
            if abs(self._target_temp - new_temp) < 1e-4:
                new_temp = self._target_temp
            self._adjust_rope_phase_for_temp(old_temp, new_temp)
            self.spin.temp = new_temp
            changed = True
        elif tdiff != 0.0:
            self._adjust_rope_phase_for_temp(self.spin.temp, self._target_temp)
            self.spin.temp = self._target_temp
            changed = True
        before = self.spin.angle
        before_phase = self.spin.phase
        self.spin.step(dt, enabled=spin, tamed=is_tamed)
        if self.spin.angle != before or self.spin.phase != before_phase:
            changed = True
        if changed:
            self.revision += 1

    def layout(self):
        entries = list(self._entries.items())
        if not entries:
            return []
        eff_weights = [e.weight * (1.0 + HOVER_ARC_BOOST * e.hover) for _, e in entries]
        total = max(1.0, sum(eff_weights))
        cursor = math.pi / 2 + self.spin.angle
        has_gap = len(entries) > 1
        segments = []
        for (aid, entry), eff_w in zip(entries, eff_weights):
            span = 2.0 * math.pi * (eff_w / total)
            gap = min(0.035, span * 0.10) if has_gap else 0.0
            start_angle = cursor + gap * 0.5
            end_angle = cursor + span - gap * 0.5
            mid_angle = cursor + span * 0.5
            alpha = max(0.0, min(1.0, entry.weight))
            segments.append(RingSegment(
                aid=aid,
                agent=entry.agent,
                start_angle=start_angle,
                end_angle=end_angle,
                mid_angle=mid_angle,
                span=span,
                weight=entry.weight,
                alpha=alpha,
                departing=entry.departing,
                hover=entry.hover,
                bubble_angle=entry.bubble_angle,
            ))
            cursor += span
        return segments

    def ship_positions(self, galaxy_radius):
        """Fixed still bubble positions inside the ring (independent of ring spin)."""
        r_ship = ship_radius(galaxy_radius)
        return {
            seg.aid: np.array([r_ship * math.cos(seg.bubble_angle), 0.0, r_ship * math.sin(seg.bubble_angle)], dtype=float)
            for seg in self.layout()
        }

    def umbilicus_points(self, seg, galaxy_radius, now_time=0.0, samples=20, seg_t=0.05):
        """Soft cubic-Bezier curve from agent's still bubble to its spinning ring segment."""
        r_ship = ship_radius(galaxy_radius)
        r_ring = ring_radius(galaxy_radius)
        dr_end = float(self.ring_cord_radial_offset(np.array([seg.mid_angle]), seg, galaxy_radius, now_time=now_time)[0])
        r_end = max(r_ship + 0.05, r_ring + dr_end - seg_t * 0.5)
        p0 = np.array([r_ship * math.cos(seg.bubble_angle), r_ship * math.sin(seg.bubble_angle)], dtype=float)
        p3 = np.array([r_end * math.cos(seg.mid_angle), r_end * math.sin(seg.mid_angle)], dtype=float)
        chord = p3 - p0
        dist = float(math.hypot(chord[0], chord[1]))
        if dist < 1e-6:
            return np.repeat(p0[None, :], samples + 1, axis=0).astype('f4')

        dir_c = chord / dist
        perp_c = np.array([-dir_c[1], dir_c[0]], dtype=float)
        r0_hat = np.array([math.cos(seg.bubble_angle), math.sin(seg.bubble_angle)], dtype=float)
        r3_hat = np.array([math.cos(seg.mid_angle), math.sin(seg.mid_angle)], dtype=float)
        phase = _agent_phase(seg.aid)
        dtheta = _shortest_angle_delta(seg.mid_angle, seg.bubble_angle)

        # C-infinity slack & live ring-temp-driven sway (smooth through dtheta = +-pi).
        w_time = self._rope_wiggle_time(now_time)
        w_amp = self.rope_wiggle_amp_scale()
        reach = min(dist, r_ring)
        slack = (0.14 * math.sin(dtheta) + 0.07 * math.sin(seg.mid_angle + phase)) * reach
        sway_amp = (0.045 + 0.036 * reach) * w_amp
        sway1 = _cord_sway(w_time, phase, sway_amp, freq=1.85)
        sway2 = _cord_sway(w_time, phase + 0.7, sway_amp * 0.85, freq=1.85)

        p1 = p0 + dir_c * (dist * 0.32) + r0_hat * (0.12 * min(1.0, dist)) + perp_c * (slack + sway1)
        p2 = p3 - dir_c * (dist * 0.28) - r3_hat * (0.28 * min(1.2, dist)) + perp_c * (slack * 0.75 + sway2)

        max_ctrl_r = max(r_ship, r_end - seg_t * 0.6)
        for ctrl in (p1, p2):
            cr = float(math.hypot(ctrl[0], ctrl[1]))
            if cr > max_ctrl_r:
                ctrl *= max_ctrl_r / cr

        u = np.linspace(0.0, 1.0, samples + 1, dtype=float)
        t = u[:, None]
        mt = 1.0 - t
        pts = (mt ** 3) * p0 + 3.0 * (mt ** 2) * t * p1 + 3.0 * mt * (t ** 2) * p2 + (t ** 3) * p3

        # Travelling multi-harmonic wiggle matching the wiggly ring, driven by live ring temp/speed.
        k_u = u * (2.0 * math.pi)
        wiggle = (
            0.55 * np.sin(1.5 * k_u - w_time * 1.85 + phase)
            + 0.30 * np.sin(2.5 * k_u + w_time * 1.15 + phase * 1.3 + 0.7)
            + 0.15 * np.sin(1.0 * k_u - w_time * 0.78 - phase * 0.7 + 1.9)
        )
        pin_env = np.sin(math.pi * u)
        pin_env[0] = 0.0
        pin_env[-1] = 0.0
        wiggle_amp = (0.018 + 0.022 * min(dist, 3.0)) * w_amp
        pts = pts + (wiggle * pin_env * wiggle_amp)[:, None] * perp_c[None, :]
        return pts.astype('f4')

    def umbilicus_mesh(self, seg, galaxy_radius, now_time=0.0, world_per_px=0.02, hovered=None, selected=None, enabled=True):
        """Build (V, 6) TRIANGLES vertices for one segment's soft curved umbilicus cord."""
        from model import rgb
        if not enabled or seg.alpha <= 0.002:
            return np.empty((0, 6), dtype='f4')
        agent = seg.agent
        entry = self._entries.get(seg.aid)
        needs_you = bool(agent.get('needs_you'))
        is_waiting = (agent.get('status') == 'idle' or agent.get('state') in WAITING_STATES) and not needs_you
        base_rgb = rgb(agent.get('family', 'gpt'))
        hover_t = max(0.0, min(1.0, seg.hover))
        px = max(0.004, float(world_per_px))
        base_t = max(0.035, min(0.09, px * 2.5))
        half_w = max(0.012, min(0.03, px * 1.0))
        seg_t = base_t * (1.0 + 0.35 * hover_t)
        chunks = self._umbilicus_chunks(
            seg, entry, base_rgb, is_waiting, galaxy_radius, now_time, half_w, seg_t,
            seg.aid == hovered, seg.aid == selected,
        )
        chunks = [c for c in chunks if len(c)]
        return np.vstack(chunks).astype('f4') if chunks else np.empty((0, 6), dtype='f4')

    def lane_cord_points(self, aid, p0_xz, p3_xz, now_time=0.0, samples=20, work_blend=0.0):
        """Soft cubic-Bezier curve from an agent's bubble to its lane cluster or magnetic work file."""
        p0 = np.asarray(p0_xz, dtype=float).reshape(2)
        p3 = np.asarray(p3_xz, dtype=float).reshape(2)
        chord = p3 - p0
        dist = float(math.hypot(chord[0], chord[1]))
        if dist < 1e-6:
            return np.repeat(p0[None, :], samples + 1, axis=0).astype('f4')

        wb = max(0.0, min(1.0, float(work_blend)))
        dir_c = chord / dist
        perp_c = np.array([-dir_c[1], dir_c[0]], dtype=float)
        lane_phase = _agent_phase(aid) + 1.3
        w_time = self._rope_wiggle_time(now_time)
        w_amp = self.rope_wiggle_amp_scale()
        reach = min(dist, 4.5)
        sign = 1.0 if math.sin(lane_phase) >= 0.0 else -1.0
        slack = sign * (0.07 + 0.06 * abs(math.sin(lane_phase))) * reach * (1.0 - 0.18 * wb)
        sway_amp = (0.032 + 0.022 * reach) * (1.0 + 0.30 * wb) * w_amp
        sway_freq = 1.35 + 0.50 * wb
        sway1 = _cord_sway(w_time, lane_phase, sway_amp, freq=sway_freq)
        sway2 = _cord_sway(w_time, lane_phase + 0.8, sway_amp * 0.85, freq=sway_freq)
        if wb > 1e-4:
            # Subtle higher-frequency springy cling shimmer while attached to a live working file.
            spring_s = 0.014 * reach * wb * w_amp * math.sin(w_time * 4.2 + lane_phase * 1.7)
            sway1 += spring_s
            sway2 -= spring_s * 0.7

        p1 = p0 + dir_c * (dist * 0.33) + perp_c * (slack + sway1)
        p2 = p3 - dir_c * (dist * 0.33) + perp_c * (slack * 0.75 + sway2)

        u = np.linspace(0.0, 1.0, samples + 1, dtype=float)
        t = u[:, None]
        mt = 1.0 - t
        pts = (mt ** 3) * p0 + 3.0 * (mt ** 2) * t * p1 + 3.0 * mt * (t ** 2) * p2 + (t ** 3) * p3

        # Travelling multi-harmonic wiggle matching the wiggly ring, driven by live ring temp/speed.
        k_u = u * (2.0 * math.pi)
        wiggle = (
            0.55 * np.sin(1.5 * k_u - w_time * 1.85 + lane_phase)
            + 0.30 * np.sin(2.5 * k_u + w_time * 1.15 + lane_phase * 1.3 + 0.7)
            + 0.15 * np.sin(1.0 * k_u - w_time * 0.78 - lane_phase * 0.7 + 1.9)
        )
        pin_env = np.sin(math.pi * u)
        pin_env[0] = 0.0
        pin_env[-1] = 0.0
        wiggle_amp = (0.016 + 0.020 * min(dist, 3.0)) * (1.0 + 0.25 * wb) * w_amp
        pts = pts + (wiggle * pin_env * wiggle_amp)[:, None] * perp_c[None, :]
        return pts.astype('f4')

    def _lane_cord_chunks(self, aid, agent, entry, p0_xz, p3_xz, alpha, hover, now_time, half_w,
                          is_hovered, is_selected, work_blend=0.0, rw_boost=0.0):
        from model import rgb
        p0 = np.asarray(p0_xz, dtype=float).reshape(2)
        p3 = np.asarray(p3_xz, dtype=float).reshape(2)
        dist = float(math.hypot(p3[0] - p0[0], p3[1] - p0[1]))
        if alpha <= 0.002 or dist < 1e-4:
            return []

        wb = max(0.0, min(1.0, float(work_blend)))
        rwb = max(0.0, min(1.0, float(rw_boost)))
        needs_you = bool(agent.get('needs_you'))
        is_waiting = (agent.get('status') == 'idle' or agent.get('state') in WAITING_STATES) and not needs_you
        base_rgb = rgb(agent.get('family', 'gpt'))
        hover_t = max(0.0, min(1.0, hover))
        focus_t = max(hover_t, 0.75 if is_hovered else 0.0, 0.55 if is_selected else 0.0)
        samples = max(20, min(36, int(round(18 + dist * 3.5))))
        pts = self.lane_cord_points(aid, p0, p3, now_time=now_time, samples=samples, work_blend=wb)
        u = np.linspace(0.0, 1.0, len(pts), dtype='f4')
        pulse_boost = _cord_pulse_boost(u, entry.pulses if entry is not None else (), now_time, mode='lane')

        base_tint = base_rgb * (0.48 if (is_waiting and wb < 0.05) else (0.80 + 0.14 * wb))
        cord_rgb = np.minimum(1.0, base_tint * (1.0 + 0.40 * focus_t + 0.22 * rwb * wb) + 0.16 * focus_t + 0.14 * rwb * wb)
        # Lane cord stays clearly fainter than the ring cord; raised ~22-25% for crisp visibility.
        if is_waiting and wb < 0.05:
            lane_a0 = (0.11 + 0.28 * focus_t) * alpha
            lane_a1 = (0.075 + 0.22 * focus_t) * alpha
            lane_ha0 = (0.038 + 0.11 * focus_t) * alpha
            lane_ha1 = (0.025 + 0.09 * focus_t) * alpha
        else:
            lane_a0 = (0.20 + 0.32 * focus_t) * alpha
            lane_a1 = (0.14 + 0.26 * focus_t) * alpha
            lane_ha0 = (0.062 + 0.12 * focus_t) * alpha
            lane_ha1 = (0.038 + 0.09 * focus_t) * alpha

        work_a0 = (0.35 + 0.36 * focus_t + 0.18 * rwb) * alpha
        work_a1 = (0.56 + 0.36 * focus_t + 0.24 * rwb) * alpha
        work_ha0 = (0.11 + 0.14 * focus_t + 0.08 * rwb) * alpha
        work_ha1 = (0.20 + 0.18 * focus_t + 0.12 * rwb) * alpha

        a0 = lane_a0 + (work_a0 - lane_a0) * wb
        a1 = lane_a1 + (work_a1 - lane_a1) * wb
        ha0 = lane_ha0 + (work_ha0 - lane_ha0) * wb
        ha1 = lane_ha1 + (work_ha1 - lane_ha1) * wb

        max_core = (0.72 + 0.24 * wb) * alpha
        max_halo = (0.45 + 0.20 * wb) * alpha
        core_a = np.minimum(max_core, a0 + (a1 - a0) * u + (0.24 + 0.12 * wb) * pulse_boost * alpha)
        halo_a = np.minimum(max_halo, ha0 + (ha1 - ha0) * u + (0.14 + 0.08 * wb) * pulse_boost * alpha)

        core_hw = (half_w * (0.72 + 0.18 * wb + 0.35 * focus_t + 0.20 * rwb * wb)) * (1.0 + (0.70 + 0.15 * wb) * pulse_boost)
        halo_hw = (half_w * (1.85 + 0.45 * wb + 0.65 * focus_t + 0.35 * rwb * wb)) * (1.0 + 0.45 * pulse_boost)
        chunks = _cord_ribbon_chunks(
            pts, cord_rgb, core_a, halo_a, core_hw, halo_hw,
            pulse_boost=pulse_boost, whiten=0.52 + 0.12 * wb,
        )
        if wb > 0.05:
            # Subtle magnetic anchor ring/glow right where the work cord clings to the file star.
            tip_pulse = max(float(pulse_boost[-1]) if len(pulse_boost) else 0.0, rwb)
            tip_r = half_w * (2.6 + 1.4 * tip_pulse) * (0.7 + 0.3 * wb)
            tip_rgb = np.minimum(1.0, cord_rgb * 1.15 + 0.25 * tip_pulse)
            c_in = np.array([*tip_rgb, min(0.85, (0.38 + 0.34 * tip_pulse) * wb * alpha)], dtype='f4')
            c_out = np.array([*tip_rgb, 0.0], dtype='f4')
            chunks.append(_disc_ring_quads(p3, 0.0, tip_r, c_in, c_out, sides=12))
        return chunks

    def lane_cord_mesh(self, aid, agent, p0_xz, p3_xz, alpha=1.0, hover=0.0, now_time=0.0,
                       world_per_px=0.02, hovered=None, selected=None, enabled=True,
                       work_blend=0.0, rw_boost=0.0):
        """Build (V, 6) TRIANGLES vertices for one agent's soft curved lane or magnetic work cord."""
        if not enabled or alpha <= 0.002:
            return np.empty((0, 6), dtype='f4')
        px = max(0.004, float(world_per_px))
        half_w = max(0.012, min(0.03, px * 1.0))
        entry = self._entries.get(aid)
        eff_hover = entry.hover if entry is not None and hover == 0.0 else hover
        chunks = self._lane_cord_chunks(
            aid, agent, entry, p0_xz, p3_xz, alpha, eff_hover, now_time, half_w,
            aid == hovered, aid == selected, work_blend=work_blend, rw_boost=rw_boost,
        )
        chunks = [c for c in chunks if len(c)]
        return np.vstack(chunks).astype('f4') if chunks else np.empty((0, 6), dtype='f4')

    def build_lane_cords_mesh(self, bubbles_xz, lane_targets_xz, agents_by_id, alphas=None,
                              now_time=0.0, world_per_px=0.02, hovered=None, selected=None, enabled=True):
        """Build (V, 6) TRIANGLES vertices for all agents' lane/magnetic-work cords (bubble -> galaxy)."""
        if not enabled or not bubbles_xz or not lane_targets_xz:
            return np.empty((0, 6), dtype='f4')
        px = max(0.004, float(world_per_px))
        half_w = max(0.012, min(0.03, px * 1.0))
        bg_chunks = []
        fg_chunks = []
        for aid, p0_xz in bubbles_xz.items():
            spec = lane_targets_xz.get(aid)
            if spec is None:
                continue
            if isinstance(spec, dict):
                p3_xz = spec.get('target_xz')
                work_blend = float(spec.get('work_blend', 0.0))
                rw_boost = float(spec.get('rw_boost', 0.0))
                alpha_scale = float(spec.get('alpha_scale', 1.0))
            else:
                p3_xz = spec
                work_blend = 0.0
                rw_boost = 0.0
                alpha_scale = 1.0
            if p3_xz is None:
                continue
            entry = self._entries.get(aid)
            agent = agents_by_id.get(aid) or (entry.agent if entry is not None else None)
            if agent is None:
                continue
            base_alpha = float(alphas[aid]) if alphas is not None and aid in alphas else (
                max(0.0, min(1.0, entry.weight)) if entry is not None else 1.0
            )
            alpha = base_alpha * max(0.0, min(1.0, alpha_scale))
            if alpha <= 0.002:
                continue
            hover_t = entry.hover if entry is not None else 0.0
            is_hovered = aid == hovered
            is_selected = aid == selected
            is_focus = is_hovered or is_selected or hover_t > 0.002 or work_blend > 0.5
            chunks = self._lane_cord_chunks(
                aid, agent, entry, p0_xz, p3_xz, alpha, hover_t, now_time, half_w,
                is_hovered, is_selected, work_blend=work_blend, rw_boost=rw_boost,
            )
            if is_focus:
                fg_chunks.extend(chunks)
            else:
                bg_chunks.extend(chunks)
        chunks = [c for c in (*bg_chunks, *fg_chunks) if len(c)]
        return np.vstack(chunks).astype('f4') if chunks else np.empty((0, 6), dtype='f4')

    def lane_cord_shuttles(self, bubbles_xz, lane_targets_xz, agents_by_id, alphas=None,
                           now_time=0.0, hovered=None, selected=None, enabled=True):
        """Build (M, 7) smooth glowing shuttle beads [wx, wz, r, g, b, a, size] riding active lane/work ropes."""
        from model import rgb
        if not enabled or not bubbles_xz or not lane_targets_xz:
            return np.empty((0, 7), dtype='f4')
        rows = []
        for aid, p0_xz in bubbles_xz.items():
            spec = lane_targets_xz.get(aid)
            if spec is None:
                continue
            if isinstance(spec, dict):
                p3_xz = spec.get('target_xz')
                work_blend = float(spec.get('work_blend', 0.0))
                alpha_scale = float(spec.get('alpha_scale', 1.0))
            else:
                p3_xz = spec
                work_blend = 0.0
                alpha_scale = 1.0
            if p3_xz is None:
                continue
            entry = self._entries.get(aid)
            if entry is None or not entry.rope_shuttles:
                continue
            agent = agents_by_id.get(aid) or entry.agent
            if agent is None:
                continue
            base_alpha = float(alphas[aid]) if alphas is not None and aid in alphas else max(0.0, min(1.0, entry.weight))
            alpha = base_alpha * max(0.0, min(1.0, alpha_scale))
            if alpha <= 0.002:
                continue
            p0 = np.asarray(p0_xz, dtype=float).reshape(2)
            p3 = np.asarray(p3_xz, dtype=float).reshape(2)
            dist = float(math.hypot(p3[0] - p0[0], p3[1] - p0[1]))
            if dist < 1e-4:
                continue
            samples = max(20, min(36, int(round(18 + dist * 3.5))))
            pts = self.lane_cord_points(aid, p0, p3, now_time=now_time, samples=samples, work_blend=work_blend)
            focus_t = max(entry.hover, 0.75 if aid == hovered else 0.0, 0.55 if aid == selected else 0.0)
            base_rgb = rgb(agent.get('family', 'gpt'))
            rows.extend(_rope_shuttle_rows(pts, entry.rope_shuttles, base_rgb, alpha, now_time, mode='lane', focus_t=focus_t))
        return np.asarray(rows, dtype='f4').reshape(-1, 7) if rows else np.empty((0, 7), dtype='f4')

    def cord_mode_shuttles(self, bubbles_xz, lane_targets_xz, agents_by_id, alphas=None,
                           now_time=0.0, hovered=None, selected=None, enabled=True, skin_cord=False):
        """Build (M, 7) smooth glowing round shuttle beads riding the live magnetic work cords in Cord mode."""
        from model import rgb
        if not enabled or not bubbles_xz or not lane_targets_xz:
            return np.empty((0, 7), dtype='f4')
        rows = []
        for aid, p0_xz in bubbles_xz.items():
            spec = lane_targets_xz.get(aid)
            if spec is None:
                continue
            if isinstance(spec, dict):
                p3_xz = spec.get('target_xz')
                work_blend = float(spec.get('work_blend', 0.0))
                alpha_scale = float(spec.get('alpha_scale', 1.0))
            else:
                p3_xz = spec
                work_blend = 0.0
                alpha_scale = 1.0
            if p3_xz is None:
                continue
            entry = self._entries.get(aid)
            if entry is None or not entry.cord_shuttles:
                continue
            agent = agents_by_id.get(aid) or entry.agent
            if agent is None:
                continue
            base_alpha = float(alphas[aid]) if alphas is not None and aid in alphas else max(0.0, min(1.0, entry.weight))
            alpha = base_alpha * max(0.0, min(1.0, alpha_scale))
            if alpha <= 0.002:
                continue
            p0 = np.asarray(p0_xz, dtype=float).reshape(2)
            p3 = np.asarray(p3_xz, dtype=float).reshape(2)
            dist = float(math.hypot(p3[0] - p0[0], p3[1] - p0[1]))
            if dist < 1e-4:
                continue
            samples = max(20, min(36, int(round(18 + dist * 3.5))))
            pts = self.lane_cord_points(aid, p0, p3, now_time=now_time, samples=samples, work_blend=work_blend)
            focus_t = max(entry.hover, 0.75 if aid == hovered else 0.0, 0.55 if aid == selected else 0.0)
            emphasis = 1.0 if (selected is None or selected == aid) else 0.12
            base_rgb = rgb(agent.get('family', 'gpt'))
            rows.extend(_cord_shuttle_rows(
                pts, entry.cord_shuttles, base_rgb, alpha, now_time,
                focus_t=focus_t, skin_cord=skin_cord, emphasis=emphasis,
            ))
        return np.asarray(rows, dtype='f4').reshape(-1, 7) if rows else np.empty((0, 7), dtype='f4')

    def umbilicus_shuttles(self, galaxy_radius, now_time=0.0, world_per_px=0.02,
                           hovered=None, selected=None, enabled=True):
        """Build (M, 7) smooth glowing shuttle beads [wx, wz, r, g, b, a, size] riding wiggly umbilicus ropes."""
        from model import rgb
        if not enabled:
            return np.empty((0, 7), dtype='f4')
        segs = self.layout()
        if not segs:
            return np.empty((0, 7), dtype='f4')
        px = max(0.004, float(world_per_px))
        base_t = max(0.035, min(0.09, px * 2.5))
        r_ship = ship_radius(galaxy_radius)
        r_ring = ring_radius(galaxy_radius)
        rows = []
        for seg in segs:
            if seg.alpha <= 0.002:
                continue
            entry = self._entries.get(seg.aid)
            if entry is None or not entry.rope_shuttles:
                continue
            hover_t = max(0.0, min(1.0, seg.hover))
            seg_t = base_t * (1.0 + 0.35 * hover_t)
            p0x, p0z = r_ship * math.cos(seg.bubble_angle), r_ship * math.sin(seg.bubble_angle)
            p3x, p3z = (r_ring - seg_t * 0.5) * math.cos(seg.mid_angle), (r_ring - seg_t * 0.5) * math.sin(seg.mid_angle)
            dist = math.hypot(p3x - p0x, p3z - p0z)
            samples = max(20, min(36, int(round(18 + dist * 3.5))))
            pts = self.umbilicus_points(seg, galaxy_radius, now_time=now_time, samples=samples, seg_t=seg_t)
            focus_t = max(hover_t, 0.75 if seg.aid == hovered else 0.0, 0.55 if seg.aid == selected else 0.0)
            base_rgb = rgb(seg.agent.get('family', 'gpt'))
            rows.extend(_rope_shuttle_rows(pts, entry.rope_shuttles, base_rgb, seg.alpha, now_time, mode='umbilicus', focus_t=focus_t))
        return np.asarray(rows, dtype='f4').reshape(-1, 7) if rows else np.empty((0, 7), dtype='f4')

    def _umbilicus_chunks(self, seg, entry, base_rgb, is_waiting, galaxy_radius, now_time, half_w, seg_t, is_hovered, is_selected):
        hover_t = max(0.0, min(1.0, seg.hover))
        focus_t = max(hover_t, 0.75 if is_hovered else 0.0, 0.55 if is_selected else 0.0)
        r_ship = ship_radius(galaxy_radius)
        r_ring = ring_radius(galaxy_radius)
        p0x, p0z = r_ship * math.cos(seg.bubble_angle), r_ship * math.sin(seg.bubble_angle)
        p3x, p3z = (r_ring - seg_t * 0.5) * math.cos(seg.mid_angle), (r_ring - seg_t * 0.5) * math.sin(seg.mid_angle)
        dist = math.hypot(p3x - p0x, p3z - p0z)
        samples = max(20, min(36, int(round(18 + dist * 3.5))))
        pts = self.umbilicus_points(seg, galaxy_radius, now_time=now_time, samples=samples, seg_t=seg_t)
        u = np.linspace(0.0, 1.0, len(pts), dtype='f4')
        pulse_boost = _cord_pulse_boost(u, entry.pulses if entry is not None else (), now_time, mode='umbilicus')

        base_tint = base_rgb * (0.50 if is_waiting else 0.85)
        cord_rgb = np.minimum(1.0, base_tint * (1.0 + 0.45 * focus_t) + 0.20 * focus_t)
        # Raised ~22-25% opacity for crisper rope presence while preserving hover & pulse contrast.
        if is_waiting:
            a0 = (0.20 + 0.52 * focus_t) * seg.alpha
            a1 = (0.30 + 0.58 * focus_t) * seg.alpha
            ha0 = (0.065 + 0.22 * focus_t) * seg.alpha
            ha1 = (0.10 + 0.28 * focus_t) * seg.alpha
        else:
            a0 = (0.32 + 0.54 * focus_t) * seg.alpha
            a1 = (0.51 + 0.46 * focus_t) * seg.alpha
            ha0 = (0.11 + 0.26 * focus_t) * seg.alpha
            ha1 = (0.17 + 0.32 * focus_t) * seg.alpha

        core_a = np.minimum(0.98 * seg.alpha, a0 + (a1 - a0) * u + 0.38 * pulse_boost * seg.alpha)
        halo_a = np.minimum(0.72 * seg.alpha, ha0 + (ha1 - ha0) * u + 0.24 * pulse_boost * seg.alpha)

        core_hw = (half_w * (0.85 + 0.45 * focus_t)) * (1.0 + 0.85 * pulse_boost)
        halo_hw = (half_w * (2.2 + 0.8 * focus_t)) * (1.0 + 0.55 * pulse_boost)
        return _cord_ribbon_chunks(pts, cord_rgb, core_a, halo_a, core_hw, halo_hw, pulse_boost=pulse_boost, whiten=0.58)

    def _ring_cord_chunks(self, seg, entry, angles, pts, base_rgb, is_waiting, needs_you, pulse,
                          now_time, half_w, seg_t, is_hovered, is_selected, has_gaps):
        """Render the ring segment itself with luminous umbilicus cord glow, sway, and pulses."""
        cord_style = 1.0
        hover_t = max(0.0, min(1.0, seg.hover))
        focus_t = max(hover_t, 0.75 if is_hovered else 0.0, 0.55 if is_selected else 0.0)
        u = np.linspace(0.0, 1.0, len(pts), dtype='f4')
        pulse_boost = _cord_pulse_boost(u, entry.pulses if entry is not None else (), now_time, mode='ring')

        if is_waiting:
            rigid_rgb = base_rgb * (0.45 + 0.20 * hover_t)
            rigid_a = (0.38 + 0.22 * hover_t) * seg.alpha
            cord_rgb = np.minimum(1.0, base_rgb * (0.50 * (1.0 + 0.45 * focus_t)) + 0.20 * focus_t)
            cord_core_a = (0.30 + 0.42 * focus_t) * seg.alpha
            cord_halo_a = (0.09 + 0.20 * focus_t) * seg.alpha
        elif needs_you:
            rigid_rgb = np.minimum(1.0, base_rgb * (0.95 + 0.35 * pulse) + 0.15 * pulse)
            rigid_a = (0.78 + 0.22 * pulse) * seg.alpha
            cord_rgb = np.minimum(1.0, base_rgb * (0.95 + 0.35 * pulse) + 0.18 * pulse)
            cord_core_a = (0.78 + 0.20 * pulse) * seg.alpha
            cord_halo_a = (0.24 + 0.24 * pulse) * seg.alpha
        else:
            rigid_rgb = base_rgb
            rigid_a = (0.82 + 0.13 * max(hover_t, 1.0 if (is_hovered or is_selected) else 0.0)) * seg.alpha
            cord_rgb = np.minimum(1.0, base_rgb * (0.85 * (1.0 + 0.45 * focus_t)) + 0.20 * focus_t)
            cord_core_a = (0.64 + 0.30 * focus_t) * seg.alpha
            cord_halo_a = (0.18 + 0.22 * focus_t) * seg.alpha

        mix_rgb = rigid_rgb * (1.0 - cord_style) + cord_rgb * cord_style
        phi = angles - self.spin.angle
        w_time = self._rope_wiggle_time(now_time)
        shimmer = (0.92 + 0.08 * np.sin(2.0 * phi - w_time * 1.85 + _agent_phase(seg.aid))).astype('f4')
        mod = (1.0 - cord_style) + cord_style * shimmer
        if has_gaps:
            # Soft glowing end taper at segment gaps so each segment feels like a luminous cord.
            edge = np.minimum(u, 1.0 - u)
            taper = np.clip(edge / 0.06, 0.0, 1.0)
            mod = mod * (1.0 - 0.22 * cord_style * (1.0 - taper)).astype('f4')

        base_core_a = rigid_a * (1.0 - cord_style) + cord_core_a * cord_style
        max_core = (0.38 if (is_waiting and focus_t <= 1e-4) else 0.98) * seg.alpha
        core_a = np.minimum(max_core, base_core_a * mod + 0.34 * pulse_boost * seg.alpha)
        halo_a = np.minimum(0.65 * seg.alpha, (cord_halo_a * cord_style) * mod + 0.20 * pulse_boost * seg.alpha)

        core_hw_rigid = seg_t * 0.5
        core_hw_cord = half_w * (0.95 + 0.45 * focus_t)
        core_hw = (core_hw_rigid * (1.0 - cord_style) + core_hw_cord * cord_style) * (1.0 + 0.85 * pulse_boost)
        halo_hw = (half_w * (2.4 + 0.9 * focus_t)) * (1.0 + 0.55 * pulse_boost)
        return _cord_ribbon_chunks(pts, mix_rgb, core_a, halo_a, core_hw, halo_hw, pulse_boost=pulse_boost, whiten=0.58)

    @staticmethod
    def _rw_ripple_envelope(entry, u, now_time):
        """Compute (rw_boost scalar in [0, 1], rw_wave per-vertex ripple in [0, 1]) from recent read/write events."""
        rw_wave = np.zeros(len(u), dtype='f4')
        rw_boost = 0.0
        if entry is None or not entry.rw_ripples:
            return rw_boost, rw_wave
        dist_mid = np.abs(u - 0.5)
        for born, op in entry.rw_ripples:
            age = now_time - born
            if 0.0 <= age <= WAVE_RW_DURATION:
                p = age / WAVE_RW_DURATION
                decay = math.exp(-age / 0.95) * (1.0 - p * p)
                rw_boost = min(1.0, rw_boost + 0.65 * decay)
                front = (0.55 * p) if op == 'read' else (0.50 * (1.0 - p))
                packet = np.exp(-(((dist_mid - front) / 0.24) ** 2))
                osc = 0.65 + 0.35 * np.cos((dist_mid - front) * 14.0 - age * 8.0)
                wave = (decay * packet * osc).astype('f4')
                rw_wave = np.maximum(rw_wave, wave)
        return float(rw_boost), rw_wave

    def waveform_bars(self, seg, galaxy_radius, epoch, now_time=0.0, world_per_px=0.02, has_gaps=None):
        """Compute segmented flat-bar animated ripple riding the wiggly ring for one segment.

        - THINKING (model reasoning/generating, no tool running): bars grow OUTWARD (`direction=+1`)
          from the outer edge of the wiggly ring, scaled by smoothed monotonic thinking gain.
        - WORKING (tool calls, reading/writing files, running commands): bars grow INWARD (`direction=-1`)
          from the inner edge of the wiggly ring toward the galaxy.
        - IDLE: no bars at all (`direction=0`, empty arrays).
        """
        from model import rgb
        arc = seg.end_angle - seg.start_angle
        empty = dict(
            a0=np.empty(0, dtype='f4'),
            a1=np.empty(0, dtype='f4'),
            r_in=np.empty(0, dtype='f4'),
            r_out=np.empty(0, dtype='f4'),
            r_base=np.empty(0, dtype='f4'),
            heights=np.empty(0, dtype='f4'),
            envelope=np.empty(0, dtype='f4'),
            c_in=np.empty((0, 4), dtype='f4'),
            c_out=np.empty((0, 4), dtype='f4'),
            phase='idle',
            direction=0,
            gain=0.0,
            rw_boost=0.0,
        )
        if seg.alpha <= 0.002 or arc <= 1e-5:
            return empty

        agent = seg.agent
        entry = self._entries.get(seg.aid)
        phase = entry.phase if entry is not None else classify_agent_phase(agent, epoch=epoch)
        if phase == 'idle':
            return empty

        base_rgb = rgb(agent.get('family', 'gpt'))
        hover_t = max(0.0, min(1.0, seg.hover))

        r_ring = ring_radius(galaxy_radius)
        max_h = wave_height(galaxy_radius)
        px = max(0.004, float(world_per_px))
        base_t = max(0.035, min(0.09, px * 2.5))
        seg_t = base_t * (1.0 + 0.35 * hover_t)
        seg_max_h = max_h * (1.0 + HOVER_WAVE_BOOST * hover_t)
        agent_phase = _agent_phase(seg.aid)

        # Hermes-collectors segmented flat-bar density: ~32 bars per 90° segment, proportional to arc.
        n_bars = max(16, min(96, int(round(math.degrees(arc) / 2.8))))
        slot_w = arc / float(n_bars)
        i_arr = np.arange(n_bars, dtype='f4')
        bar_a0 = (seg.start_angle + (i_arr + 0.16) * slot_w).astype('f4')
        bar_a1 = (seg.start_angle + (i_arr + 0.84) * slot_w).astype('f4')
        bar_mid = (0.5 * (bar_a0 + bar_a1)).astype('f4')
        u = ((i_arr + 0.5) / float(n_bars)).astype('f4')

        # Smooth Gaussian bell envelope along the segment: peaks mid-segment, tapers to ~0 at both ends.
        env = bell_envelope(u)

        bar_dr = self.ring_cord_radial_offset(bar_mid, seg, galaxy_radius, now_time=now_time).astype('f4')

        if phase == 'thinking':
            gain = max(0.0, min(1.0, float(entry.thinking_gain if entry is not None else compute_thinking_gain_target(agent))))
            gain_scale = THINK_MIN_GAIN_SCALE + (THINK_MAX_GAIN_SCALE - THINK_MIN_GAIN_SCALE) * gain
            # Silky Hermes-style animated travelling ripple wave inside the bell envelope.
            w1 = 0.5 + 0.5 * np.sin(now_time * 3.1 - u * (4.0 * math.pi) + agent_phase)
            w2 = 0.5 + 0.5 * np.sin(now_time * 4.9 - u * (7.0 * math.pi) + agent_phase * 1.3)
            w3 = 0.5 + 0.5 * np.sin(now_time * 2.0 - u * (2.0 * math.pi) - agent_phase * 0.7)
            wave_shape = (0.18 + 0.44 * w1 + 0.24 * w2 + 0.14 * w3).astype('f4')
            swell = 0.93 + 0.07 * math.sin(now_time * 2.3 + agent_phase)
            heights = np.minimum(seg_max_h, wave_shape * swell * gain_scale * seg_max_h * env).astype('f4')

            r_base = (r_ring + seg_t * 0.5 + bar_dr).astype('f4')
            r_in = r_base
            r_out = (r_base + heights).astype('f4')

            base_c_rgb = np.broadcast_to((base_rgb * (0.86 + 0.10 * gain)).astype('f4'), (n_bars, 3))
            tip_c_rgb = np.broadcast_to(
                np.minimum(1.0, base_rgb * (1.20 + 0.16 * gain) + 0.16 + 0.12 * gain).astype('f4'),
                (n_bars, 3),
            )
            # Partially see-through (~50-60% opacity) so ring and galaxy show through while keeping luminous glow.
            base_a = np.full(n_bars, min(0.62, (0.48 + 0.08 * hover_t) * seg.alpha), dtype='f4')
            tip_a = np.full(n_bars, min(0.64, (0.58 + 0.06 * hover_t) * seg.alpha), dtype='f4')
            c_in = np.column_stack((base_c_rgb, base_a)).astype('f4')
            c_out = np.column_stack((tip_c_rgb, tip_a)).astype('f4')
            return dict(
                a0=bar_a0,
                a1=bar_a1,
                r_in=r_in,
                r_out=r_out,
                r_base=r_base,
                heights=heights,
                envelope=env,
                c_in=c_in,
                c_out=c_out,
                phase='thinking',
                direction=1,
                gain=gain,
                rw_boost=0.0,
            )

        # WORKING: animated segmented ripple bars growing INWARD toward the galaxy.
        rw_boost, rw_wave = self._rw_ripple_envelope(entry, u, now_time)
        freq_scale = 1.0 + 0.45 * rw_boost
        w1 = 0.5 + 0.5 * np.sin(now_time * (3.7 * freq_scale) - u * (4.0 * math.pi) + agent_phase)
        w2 = 0.5 + 0.5 * np.sin(now_time * (5.8 * freq_scale) - u * (7.0 * math.pi) + agent_phase * 1.3)
        w3 = 0.5 + 0.5 * np.sin(now_time * (2.4 * freq_scale) - u * (2.0 * math.pi) - agent_phase * 0.6)
        work_wave = (0.16 + 0.44 * w1 + 0.26 * w2 + 0.14 * w3 + 0.24 * rw_wave).astype('f4')

        # Gently modulate with smoothed activity buckets when present (keeps segmented wave silhouette).
        if entry is not None and entry.wave_heights:
            step = entry.wave_step
            eff_epoch = float(epoch) if isinstance(epoch, (int, float)) and math.isfinite(epoch) else float(now_time)
            f_head = eff_epoch / step
            b_coord = f_head - (1.0 - u) * float(WAVE_BUCKETS - 1)
            b0 = np.floor(b_coord).astype(int)
            b1 = b0 + 1
            t_frac = b_coord - b0
            s_blend = (0.5 - 0.5 * np.cos(math.pi * t_frac)).astype('f4')
            wh = entry.wave_heights
            v0 = np.fromiter((max(0.0, float(wh.get(int(k), 0.0))) for k in b0), dtype='f4', count=n_bars)
            v1 = np.fromiter((max(0.0, float(wh.get(int(k), 0.0))) for k in b1), dtype='f4', count=n_bars)
            eased_vals = (v0 * (1.0 - s_blend) + v1 * s_blend).astype('f4')
            if bool(np.any(eased_vals > 1e-4)):
                peak = max(1.0, entry.wave_peak)
                norm_data = np.clip(eased_vals / peak, 0.0, 1.0)
                if n_bars >= 5:
                    padded = np.pad(norm_data, 1, mode='edge')
                    norm_data = (0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]).astype('f4')
                work_wave = np.minimum(1.18, 0.62 * work_wave + 0.42 * norm_data + 0.18 * rw_wave).astype('f4')

        inward_cap = min(seg_max_h * 0.84, max(0.26, (r_ring - ship_radius(galaxy_radius)) * 1.05))
        work_scale = min(1.0, 0.68 + 0.24 * rw_boost + 0.08 * hover_t)
        heights = np.minimum(inward_cap, work_wave * work_scale * inward_cap * env).astype('f4')

        r_base = (r_ring - seg_t * 0.5 + bar_dr).astype('f4')
        r_out = r_base
        r_in = np.maximum(0.12, r_base - heights).astype('f4')
        heights = (r_out - r_in).astype('f4')

        base_c_rgb = np.broadcast_to((base_rgb * 0.88).astype('f4'), (n_bars, 3))
        tip_c_rgb = np.minimum(1.0, base_rgb * (1.18 + 0.18 * rw_boost) + 0.16 + 0.18 * rw_wave[:, None]).astype('f4')
        base_a = np.full(n_bars, min(0.62, (0.48 + 0.08 * hover_t) * seg.alpha), dtype='f4')
        tip_a = np.minimum(0.65 * seg.alpha, (0.56 + 0.06 * hover_t + 0.05 * rw_wave) * seg.alpha).astype('f4')
        c_in = np.column_stack((tip_c_rgb, tip_a)).astype('f4')
        c_out = np.column_stack((base_c_rgb, base_a)).astype('f4')
        return dict(
            a0=bar_a0,
            a1=bar_a1,
            r_in=r_in,
            r_out=r_out,
            r_base=r_base,
            heights=heights,
            envelope=env,
            c_in=c_in,
            c_out=c_out,
            phase='working',
            direction=-1,
            gain=0.0,
            rw_boost=rw_boost,
        )

    def build_mesh(self, galaxy_radius, epoch, now_time=0.0, world_per_px=0.02, hovered=None, selected=None, show_cords=True):
        from model import rgb
        segs = self.layout()
        if not segs:
            return np.empty((0, 6), dtype='f4')

        r_ring = ring_radius(galaxy_radius)
        max_h = wave_height(galaxy_radius)
        px = max(0.004, float(world_per_px))
        base_t = max(0.035, min(0.09, px * 2.5))
        half_w = max(0.012, min(0.03, px * 1.0))
        pulse = 0.5 + 0.5 * math.sin(now_time * 5.0)
        umbilicus_bg = []
        umbilicus_fg = []
        ring_chunks = []

        for seg in segs:
            arc = seg.end_angle - seg.start_angle
            if seg.alpha <= 0.002 or arc <= 1e-5:
                continue
            agent = seg.agent
            entry = self._entries.get(seg.aid)
            needs_you = bool(agent.get('needs_you'))
            is_waiting = (agent.get('status') == 'idle' or agent.get('state') in WAITING_STATES) and not needs_you
            base_rgb = rgb(agent.get('family', 'gpt'))
            hover_t = max(0.0, min(1.0, seg.hover))
            is_hovered = seg.aid == hovered
            is_selected = seg.aid == selected
            is_focus = is_hovered or is_selected or hover_t > 0.002

            seg_t = base_t * (1.0 + 0.35 * hover_t)
            seg_max_h = max_h * (1.0 + HOVER_WAVE_BOOST * hover_t)

            if show_cords:
                cord_chunks = self._umbilicus_chunks(
                    seg, entry, base_rgb, is_waiting, galaxy_radius, now_time, half_w, seg_t, is_hovered, is_selected
                )
                if is_focus:
                    umbilicus_fg.extend(cord_chunks)
                else:
                    umbilicus_bg.extend(cord_chunks)

            has_gaps = len(segs) > 1
            n_steps = max(6, int(math.ceil(math.degrees(arc) / 2.5)))
            edges = np.linspace(seg.start_angle, seg.end_angle, n_steps + 1)
            r_pts = r_ring + self.ring_cord_radial_offset(edges, seg, galaxy_radius, now_time=now_time)
            r_mid = (0.5 * (r_pts[:-1] + r_pts[1:])).astype('f4')
            pts = np.column_stack((r_pts * np.cos(edges), r_pts * np.sin(edges))).astype('f4')
            a0, a1 = edges[:-1], edges[1:]

            bars = self.waveform_bars(
                seg, galaxy_radius, epoch, now_time=now_time, world_per_px=world_per_px, has_gaps=has_gaps,
            )

            if is_focus:
                band_rgb = np.minimum(1.0, base_rgb * 0.7 + 0.3)
                hover_band_a = max(0.18 * hover_t, 0.06 if is_hovered else 0.0)
                band_alpha = max(hover_band_a, 0.12 if is_selected else 0.0) * seg.alpha
                band_c = np.array([*band_rgb, band_alpha], dtype='f4')
                if bars['direction'] < 0:
                    band_in = np.maximum(0.15, r_mid - seg_max_h * 0.85 - seg_t)
                    band_out = r_mid + seg_t * 1.4
                elif bars['direction'] > 0:
                    band_in = r_mid - seg_t * 1.5
                    band_out = r_mid + seg_max_h + seg_t * 1.2
                else:
                    band_in = r_mid - seg_t * 1.5
                    band_out = r_mid + seg_t * 1.5
                ring_chunks.append(_arc_quads(a0, a1, band_in, band_out, band_c, band_c))
                edge_rgb = np.minimum(1.0, base_rgb * 1.25 + 0.25)
                edge_a = max(0.85 * hover_t, 0.35 if is_hovered else 0.0, 0.85 if is_selected else 0.0) * seg.alpha
                edge_c = np.array([*edge_rgb, edge_a], dtype='f4')
                ring_chunks.append(_arc_quads(a0, a1, r_mid - seg_t * 1.5, r_mid - seg_t * 0.9, edge_c, edge_c))

            ring_chunks.extend(self._ring_cord_chunks(
                seg, entry, edges, pts, base_rgb, is_waiting, needs_you, pulse,
                now_time, half_w, seg_t, is_hovered, is_selected, has_gaps,
            ))

            if needs_you:
                rim_rgb = np.minimum(1.0, base_rgb * (0.9 + 0.4 * pulse) + 0.25 * pulse)
                rim_c = np.array([*rim_rgb, (0.55 + 0.40 * pulse) * seg.alpha], dtype='f4')
                ring_chunks.append(_arc_quads(a0, a1, r_mid + seg_t * 0.55, r_mid + seg_t * 1.35, rim_c, rim_c))

            if len(bars['a0']):
                bar_pad_a = 0.22 * (bars['a1'] - bars['a0'])
                glow_a0 = (bars['a0'] - bar_pad_a).astype('f4')
                glow_a1 = (bars['a1'] + bar_pad_a).astype('f4')
                glow_pad_r = np.minimum(0.035, bars['heights'] * 0.14).astype('f4')
                zero_a = np.zeros(len(bars['a0']), dtype='f4')
                if bars['direction'] > 0:
                    glow_in = bars['r_in']
                    glow_out = (bars['r_out'] + glow_pad_r).astype('f4')
                    glow_c_in = np.column_stack((bars['c_out'][:, :3], bars['c_in'][:, 3] * 0.34)).astype('f4')
                    glow_c_out = np.column_stack((bars['c_out'][:, :3], zero_a)).astype('f4')
                else:
                    glow_in = np.maximum(0.10, bars['r_in'] - glow_pad_r).astype('f4')
                    glow_out = bars['r_out']
                    glow_c_in = np.column_stack((bars['c_in'][:, :3], zero_a)).astype('f4')
                    glow_c_out = np.column_stack((bars['c_in'][:, :3], bars['c_out'][:, 3] * 0.34)).astype('f4')
                ring_chunks.append(_arc_quads(glow_a0, glow_a1, glow_in, glow_out, glow_c_in, glow_c_out))
                ring_chunks.append(_arc_quads(
                    bars['a0'], bars['a1'], bars['r_in'], bars['r_out'], bars['c_in'], bars['c_out'],
                ))

        chunks = [c for c in (*umbilicus_bg, *umbilicus_fg, *ring_chunks) if len(c)]
        return np.vstack(chunks).astype('f4') if chunks else np.empty((0, 6), dtype='f4')

    def hit_test(self, local_x, local_y, vw, vh, camera, galaxy_radius):
        if vw <= 0 or vh <= 0 or camera.distance <= 0:
            return None
        segs = self.layout()
        if not segs:
            return None
        wx = camera.target[0] + (2.0 * local_x / vw - 1.0) * camera.distance * (vw / vh)
        wz = camera.target[2] + (2.0 * local_y / vh - 1.0) * camera.distance
        r = math.hypot(wx, wz)
        r_ring = ring_radius(galaxy_radius)
        max_h = wave_height(galaxy_radius)
        world_per_px = 2.0 * camera.distance / vh
        r_min = max(0.35, r_ring - max(0.30, world_per_px * 18.0, max_h * 0.85))
        pad_out = max(0.22, world_per_px * 14.0)
        if not (r_min <= r <= r_ring + max_h * (1.0 + HOVER_WAVE_BOOST) + pad_out):
            return None
        theta = math.atan2(wz, wx)
        two_pi = 2.0 * math.pi
        for seg in segs:
            if seg.alpha <= 0.01 or seg.span <= 1e-5:
                continue
            r_max = r_ring + max_h * (1.0 + HOVER_WAVE_BOOST * seg.hover) + pad_out
            if r > r_max:
                continue
            if seg.span >= two_pi - 1e-5:
                return seg.aid
            slot_start = seg.mid_angle - seg.span * 0.5
            offset = (theta - slot_start) % two_pi
            if 0.0 <= offset <= seg.span:
                return seg.aid
        return None

    def label_specs(self, galaxy_radius, camera, width, height, selected=None, hovered=None, text_scale=1.0):
        segs = self.layout()
        if not segs or width <= 0 or height <= 0 or camera.distance <= 0:
            return []
        r_label_in = label_radius(galaxy_radius)
        r_ring = ring_radius(galaxy_radius)
        r_label_out = r_ring + 0.24
        radii = [
            r_label_out if (
                (self._entries.get(s.aid).phase if s.aid in self._entries else classify_agent_phase(s.agent)) == 'working'
            ) else r_label_in
            for s in segs
        ]
        points = np.array([[r * math.cos(s.mid_angle), 0.0, r * math.sin(s.mid_angle)] for s, r in zip(segs, radii)], dtype=float)
        screen, visible = hud.project_points(points, camera.matrix(width / height), width, height)
        px_per_world = height / (2.0 * camera.distance)
        font_size = float(np.clip(10.5 * camera.zoom_factor, 8.5, 16.0)) * text_scale
        out = []
        for seg, (sx, sy), live in zip(segs, screen, visible):
            if not live or seg.alpha <= 0.05:
                continue
            arc_px = seg.span * (r_ring * px_per_world)
            if arc_px < 22.0:
                continue
            agent = seg.agent
            family = hud.FAMILY.get(agent.get('family'), agent.get('family') or '?')
            lane = agent.get('lane')
            if lane == 'Unknown lane':
                lane = None
            task = agent.get('task') or agent.get('label')
            parts = [family]
            if lane:
                parts.append(lane)
            if task and task != lane:
                parts.append(task)
            raw_label = ' · '.join(parts)
            needs_you = bool(agent.get('needs_you'))
            if needs_you:
                raw_label = '! ' + raw_label
            seg_font_size = font_size * (1.0 + 0.12 * seg.hover)
            text = hud.fit(raw_label, max(42.0, min(260.0, arc_px * 0.85)), seg_font_size)
            is_waiting = (agent.get('status') == 'idle' or agent.get('state') in WAITING_STATES) and not needs_you
            is_focus = (seg.aid == selected) or (seg.aid == hovered)
            base_c = hud.COLORS.get(agent.get('family'), hud.COLORS['gpt'])
            if is_focus:
                rgba = (255, 245, 210, int(255 * seg.alpha))
            elif needs_you:
                rgba = (255, 200, 140, int(255 * seg.alpha))
            elif is_waiting:
                rgba = (*(int(c * 0.65) for c in base_c), int(155 * seg.alpha))
            else:
                rgba = (*(min(255, int(c * 0.85 + 38)) for c in base_c), int(230 * seg.alpha))
            out.append((text, float(sx), float(sy), seg_font_size, rgba, 'center', 'center', upright_arc_rotation_deg(seg.mid_angle)))
        return out
