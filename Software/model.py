"""
model.py
Shared data model + trajectory-building helpers for the multi-page
trajectory app (Live View / Timeline / per-trajectory tabs / axis limits).
"""

from MULTI import MultiAxisTrajectory

# Fixed, per-axis displacement range. Never changes at runtime -- only 'd'
# itself (the actual displacement value) is user-editable, via sliders, per
# trajectory. Index matches the platform's 6 DOF: 0-2 translation
# (X1,X2,X3), 3-5 rotation (R1,R2,R3).
D_LIMITS = [
    {'label': 'X1', 'd_min': -70,  'd_max': 70},
    {'label': 'X2', 'd_min': -70,  'd_max': 70},
    {'label': 'X3', 'd_min': -70,  'd_max': 70},
    {'label': 'R1', 'd_min': -1, 'd_max': 1},
    {'label': 'R2', 'd_min': -1, 'd_max': 1},
    {'label': 'R3', 'd_min': -1, 'd_max': 1},
]
N_AXES = len(D_LIMITS)
X_AXES = (0, 1, 2)
R_AXES = (3, 4, 5)

# Mutable: one shared v_max/a_max/j_max for all 3 X axes, one shared set for
# all 3 R axes -- editable from the "Axis Limits" tab. Starting values are a
# reasonable baseline, not a reproduction of the previous per-axis-distinct
# defaults (X1/X2 vs X3, R1 vs R2/R3) -- review before running on hardware.
_group_limits = {
    'X': {'v_max': 60.0, 'a_max': 70.0, 'j_max': 230.0},
    'R': {'v_max': 2, 'a_max': 1, 'j_max': 60.0},
}


def get_group_limits(group):
    """group is 'X' or 'R'. Returns a copy: {'v_max':, 'a_max':, 'j_max':}."""
    return dict(_group_limits[group])


def set_group_limits(group, v_max, a_max, j_max):
    _group_limits[group] = {'v_max': v_max, 'a_max': a_max, 'j_max': j_max}


def axis_defaults():
    """The current effective 6-axis defaults (d_min/d_max fixed, v/a/j taken
    from whichever group -- X or R -- the axis belongs to). Called fresh
    wherever needed rather than cached, since group limits can change at
    runtime from the Axis Limits tab."""
    result = []
    for i, base in enumerate(D_LIMITS):
        group = 'X' if i in X_AXES else 'R'
        entry = dict(base)
        entry.update(_group_limits[group])
        result.append(entry)
    return result


def new_trajectory_spec(traj_id, name=None, offset=0.0):
    """A fresh trajectory entry for the shared `timeline` list."""
    return {
        'id': traj_id,
        'name': name or f'Move {traj_id + 1}',
        'offset': offset,      # start time on the global timeline, seconds -- set by dragging
        'd': [0.0] * N_AXES,   # per-axis displacement, set via sliders
    }


def build_multiaxis(spec):
    """Build + sync a MultiAxisTrajectory from a spec's current 'd' values,
    using the CURRENT X/R group limits for v_max/a_max/j_max (never
    overridden per-trajectory -- shared across all trajectories at all
    times, so this always reflects the latest Axis Limits tab settings)."""
    axis_list = []
    defaults = axis_defaults()
    for i, d_val in enumerate(spec['d']):
        cfg = {k: v for k, v in defaults[i].items()
               if k in ('v_max', 'a_max', 'j_max')}
        cfg['d'] = d_val
        axis_list.append(cfg)
    mat = MultiAxisTrajectory(axis_list)
    mat.sync()
    return mat


def sample_clamped(mat, spec, t):
    """Sample a MultiAxisTrajectory, with explicit behaviour outside its
    [0, total_duration] domain:
      - t < 0                : hasn't started yet -> position 0, vel/acc 0
      - t > total_duration   : finished -> position HOLDS at the target
                                displacement (spec['d']), vel/acc 0

    Holding position at the target after completion is what makes multiple
    trajectories on the timeline stack correctly -- each one's contribution
    ramps 0 -> d over its own window and then stays at d, rather than
    snapping back to 0 the moment it finishes (which caused the position
    graph to jump/reset when moving from one trajectory to the next).

    Written explicitly rather than relying on MULTI.sample()'s own
    out-of-range behaviour: with free-positioned, possibly-overlapping
    trajectories, most axes will be queried well before/after their own
    span on every timestep, and this code drives real motor commands, so
    an unverified assumption about extrapolation isn't acceptable here.
    """
    zero = [0.0] * N_AXES
    if t < 0:
        return zero, zero, zero
    if t > mat.total_duration:
        return list(spec['d']), zero, zero
    return mat.sample(t)


def timeline_span(specs, built):
    """Overall duration covering every trajectory on the timeline."""
    if not specs:
        return 0.0
    return max(spec['offset'] + mat.total_duration
                for spec, mat in zip(specs, built))


def sample_timeline(specs, built, t):
    """Sum every trajectory's contribution that's active (or completed and
    holding) at time t. specs/built must be aligned (zip pairs spec[i] with
    its built MultiAxisTrajectory)."""
    p_total = [0.0] * N_AXES
    v_total = [0.0] * N_AXES
    a_total = [0.0] * N_AXES
    for spec, mat in zip(specs, built):
        p, v, a = sample_clamped(mat, spec, t - spec['offset'])
        for i in range(N_AXES):
            p_total[i] += p[i]
            v_total[i] += v[i]
            a_total[i] += a[i]
    return p_total, v_total, a_total
