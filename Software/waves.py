"""
waves.py -- seeded, Froude-scaled JONSWAP sea state -> 6-DOF platform motion.
No GUI code: used by wave_panel.py, and portable to the Pi/web version as-is.

Model (first pass, before real response data)
---------------------------------------------
1. A JONSWAP spectrum from FULL-SCALE Hs [m], Tp [s] and peak enhancement
   gamma is Froude-scaled to the model with scale factor lam:
       lengths / lam,  times / sqrt(lam),  angles and accelerations unchanged.
2. The spectrum is discretised into harmonics of a repeat period T_rep
   (model seconds), so the signal is exactly periodic and can loop forever
   without a seam. Each component gets a phase (and optionally a Rayleigh
   amplitude) from the seed.
3. Six "base" signals describe a body that rides the wave surface (deep
   water, linear theory), in the SHIP frame (x = bow, y = port, z = up), for
   waves travelling toward heading beta measured from the bow toward port
   (naval convention: 0 = following seas, 90 = beam, 180 = head seas):
       surge X1 = xi * cos(beta)      xi    : surface particle drift along the wave
       sway  X2 = xi * sin(beta)      eta   : surface elevation
       heave X3 = eta                 slope : surface slope along the wave
       roll  R1 = +slope * sin(beta)  (tilts the platform with the surface)
       pitch R2 = -slope * cos(beta)
       yaw   R3 = slope               (no wave analogue -- placeholder, default 0)
4. The ship response is a constant FACTOR per DoF (a flat RAO): motion = factor
   x base. Rotations happen about a configurable centre of rotation (see
   apply_pivot): the IK itself always rotates about the centroid of the
   upper joints, so a pivot below/above that is turned into the matching
   extra translation. All factors 1 (yaw 0) = rides the surface like a small buoy. The
   factors are dimensionless, so they are the same at model and full scale.
   Real RAOs later: multiply each component's complex amplitude by
   H_dof(omega) in WaveSeries.__init__ instead of a constant.

Reproducibility: the seed feeds numpy's PCG64 bit generator and only
Generator.random() is used (raw uniform doubles; the Rayleigh draw is done
here by hand), so the same seed + settings give the same waves on any machine
and numpy version, and a JS port can be checked against it.
"""

import math
import numpy as np

G = 9.81

DOFS = ['Surge', 'Sway', 'Heave', 'Roll', 'Pitch', 'Yaw']
AXES = ['X1', 'X2', 'X3', 'R1', 'R2', 'R3']
MOUNTS = {'+X1': 0, '+X2': 90, '\u2212X1': 180, '\u2212X2': 270}   # bow direction on the platform


def mount_matrix(mount_deg):
    """6x6 map from ship-frame motion (surge, sway, heave, roll, pitch, yaw)
    to platform axes (X1, X2, X3, R1, R2, R3) when the bow points `mount_deg`
    from +X1 toward +X2. Multiples of 90 only, so it is an exact signed
    permutation; rotations use the small-angle (rotation-vector) mapping."""
    c = int(round(math.cos(math.radians(mount_deg))))
    s = int(round(math.sin(math.radians(mount_deg))))
    R = np.array([[c, -s], [s, c]], float)
    M = np.eye(6)
    M[:2, :2] = R
    M[3:5, 3:5] = R
    return M


def axis_labels(mount_deg):
    """Platform axis (with sign) each ship DoF drives, e.g. pitch -> '\u2212R1'."""
    M = mount_matrix(mount_deg)
    out = []
    for j in range(6):
        k = int(np.argmax(np.abs(M[:, j])))
        sign = '' if j in (2, 5) else ('+' if M[k, j] > 0 else '\u2212')
        out.append(sign + AXES[k])
    return out


def sea_type(heading_deg):
    """Naval name for a relative wave heading (0 following, 180 head)."""
    mu = abs(((heading_deg + 180.0) % 360.0) - 180.0)      # fold to 0..180
    if mu < 30:
        return 'following seas'
    if mu < 60:
        return 'stern quartering seas'
    if mu <= 120:
        return 'beam seas'
    if mu <= 150:
        return 'bow quartering seas'
    return 'head seas'


SEA_KEYS = ('Hs', 'Tp', 'gamma', 'scale', 'heading_deg', 'seed', 'random_amp',
            'w_lo', 'w_hi', 'repeat_s')


def jonswap(w, Hs, Tp, gamma):
    """JONSWAP S(w) [m^2 s/rad] (DNV-RP-C205 form). Callers normalise to Hs."""
    wp = 2 * np.pi / Tp
    sigma = np.where(w <= wp, 0.07, 0.09)
    r = np.exp(-(w - wp) ** 2 / (2 * sigma ** 2 * wp ** 2))
    a_gamma = 1 - 0.287 * np.log(gamma)
    return (a_gamma * 5 / 16 * Hs ** 2 * wp ** 4 * w ** -5
            * np.exp(-1.25 * (wp / w) ** 4) * gamma ** r)


class WaveSeries:
    """One repeat period of the six unit-factor base signals, sampled at dt.

    base[j] is in mm (j = 0..2) or rad (j = 3..5); motion = factor_j * base[j].
    """

    def __init__(self, s, dt):
        self.dt = dt
        lam = float(s['scale'])
        self.Hs_m = float(s['Hs']) / lam                 # model Hs, m
        self.Tp_m = float(s['Tp']) / math.sqrt(lam)      # model Tp, s
        wp = 2 * math.pi / self.Tp_m

        M = int(round(float(s['repeat_s']) / dt))
        M += M % 2
        self.M = M
        self.T_rep = M * dt
        dw = 2 * math.pi / self.T_rep
        w_nyq = math.pi / dt
        m_lo = max(1, math.ceil(s['w_lo'] * wp / dw))
        m_hi = min(math.floor(s['w_hi'] * wp / dw), math.floor(0.8 * w_nyq / dw), M // 2 - 1)
        if m_hi <= m_lo:
            raise ValueError('frequency band is empty -- check Tp, scale, band and repeat period')
        m = np.arange(m_lo, m_hi + 1)
        w = m * dw
        self.omega = w

        # Normalise so the FULL spectrum has exactly 4*sqrt(m0) = Hs; the
        # band cut [w_lo, w_hi] x wp then shows up as a slightly lower Hs.
        w_all = np.linspace(0.05 * wp, 20 * wp, 200000)
        trapz = getattr(np, 'trapezoid', None) or np.trapz    # numpy 2 renamed it
        m0_all = trapz(jonswap(w_all, 1.0, self.Tp_m, s['gamma']), w_all)
        S = jonswap(w, 1.0, self.Tp_m, s['gamma']) * (self.Hs_m ** 2 / 16) / m0_all

        rng = np.random.default_rng(int(s['seed']))
        u = rng.random((2, len(w)))                # stable across numpy versions
        phase = 2 * math.pi * u[1]
        if s['random_amp']:
            amp = np.sqrt(S * dw) * np.sqrt(-2 * np.log1p(-u[0]))   # Rayleigh
        else:
            amp = np.sqrt(2 * S * dw)
        C = amp * np.exp(1j * phase)               # complex amplitude, m
        k = w ** 2 / G                             # deep-water wavenumber

        def synth(coef):
            Z = np.zeros(M, dtype=complex)
            Z[m] = coef
            return (np.fft.ifft(Z) * M).real

        eta = synth(C)                 # elevation, m
        xi = synth(-1j * C)            # horizontal particle drift, m
        slope = synth(-1j * k * C)     # surface slope along the wave, rad
        b = math.radians(float(s['heading_deg']))
        self.base = np.stack([
            xi * math.cos(b) * 1000.0,
            xi * math.sin(b) * 1000.0,
            eta * 1000.0,
            slope * math.sin(b),
            -slope * math.cos(b),
            slope,
        ])
        self.n_components = len(w)
        self.Hs_band_mm = 4 * float(np.std(eta)) * 1000.0
        self.scale = lam

    def at(self, t):
        """Base signals at time t (s, wraps every T_rep), linear interpolation."""
        x = (t / self.dt) % self.M
        i = int(x)
        f = x - i
        return self.base[:, i] * (1 - f) + self.base[:, (i + 1) % self.M] * f


class BatchIK:
    """Vectorised copy of SPIK.StewartPlatform.position + the app's
    R1(a) @ R2(b) @ R3(c) rotation convention, for checking whole series."""

    def __init__(self, platform):
        n = len(platform.base)
        self.base_next = np.array([platform.base[(i + 1) % n] for i in range(n)], float)
        self.rel = np.array([np.ravel(platform.relative_end[i])[:3] for i in range(n)], float)
        self.h = np.array([0.0, 0.0, float(platform.height)])

    def legs(self, poses):
        poses = np.atleast_2d(np.asarray(poses, float))
        a, b, c = (poses[:, k:k + 1] for k in (3, 4, 5))       # (N, 1) each
        ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
        # R1(a) @ R2(b) @ R3(c) written out; only the first two columns are
        # needed because the platform joints lie in z = 0 of the top frame.
        r00, r01 = cb * cc, -cb * sc
        r10, r11 = ca * sc + sa * sb * cc, ca * cc - sa * sb * sc
        r20, r21 = sa * sc - ca * sb * cc, sa * cc + ca * sb * sc
        x, y = self.rel[:, 0], self.rel[:, 1]                    # (6,)
        bx, by, bz = self.base_next.T
        dx = r00 * x + r01 * y + poses[:, 0:1] + self.h[0] - bx
        dy = r10 * x + r11 * y + poses[:, 1:2] + self.h[1] - by
        dz = r20 * x + r21 * y + poses[:, 2:3] + self.h[2] - bz
        return np.sqrt(dx * dx + dy * dy + dz * dz)              # (N, 6)


def _z_axis(roll, pitch):
    """Third column of R1(roll) @ R2(pitch) @ R3(yaw) -- independent of yaw."""
    return np.stack([np.sin(pitch), -np.sin(roll) * np.cos(pitch),
                     np.cos(roll) * np.cos(pitch)], axis=-1)


def apply_pivot(poses, start_pose, pivot_mm):
    """Make rotations happen about a point `pivot_mm` above (negative: below)
    the centroid of the upper joints, which is where the IK rotates.

    The pivot is fixed in the platform frame. For an IK pose (t, R) it sits at
    t + H + R p with p = (0, 0, pivot). Keeping it where the wave translation
    alone puts it (start pivot + delta t) needs t = t_wave + (R0 - R) p, i.e.
    an extra translation pivot * (z0 - z), with z the platform's z-axis.
    At pivot 0 (or no rotation) nothing changes.
    """
    poses = np.array(np.atleast_2d(poses), float)
    if pivot_mm:
        start_pose = np.asarray(start_pose, float)
        z0 = _z_axis(start_pose[3], start_pose[4])
        poses[:, :3] += pivot_mm * (z0 - _z_axis(poses[:, 3], poses[:, 4]))
    return poses


def check(series, ik, gains, start_pose, limits, leg_a_max, ramp_s, pivot_mm=0.0,
          mount_deg=0):
    """Run one full repeat period through the IK and compare with the limits.

    limits: {'L_min': (6,), 'L_max': (6,), 'leg_v_max': mm/s}
    Returns a report dict; report['ok'] is the verdict.
    """
    def peaks(g):
        poses = apply_pivot(np.asarray(start_pose, float) + (M @ (g[:, None] * series.base)).T,
                            start_pose, pivot_mm)
        L = ik.legs(poses)
        dt = series.dt
        v = (np.roll(L, -1, 0) - np.roll(L, 1, 0)) / (2 * dt)      # periodic
        acc = (np.roll(L, -1, 0) - 2 * L + np.roll(L, 1, 0)) / dt ** 2
        L0 = ik.legs([start_pose])[0]
        dev = np.max(np.abs(L - L0))
        # Ramp in/out (and smoothed factor changes) add at most
        # |deviation| * pi / (2 * ramp) on top of the steady leg speed.
        v_peak = float(np.max(np.abs(v))) + dev * math.pi / (2 * ramp_s)
        return L, v_peak, float(np.max(np.abs(acc))), poses

    def fits(g):
        L, v_peak, a_peak, _ = peaks(g)
        return (np.all(L.min(0) >= limits['L_min'] - 1e-9)
                and np.all(L.max(0) <= limits['L_max'] + 1e-9)
                and v_peak <= limits['leg_v_max'] and a_peak <= leg_a_max)

    M = mount_matrix(mount_deg)
    gains = np.asarray(gains, float)
    L, v_peak, a_peak, poses = peaks(gains)
    L0 = ik.legs([start_pose])[0]
    ext_lo = L.min(0) - L0
    ext_hi = L.max(0) - L0
    over_ext = bool(np.any(L.min(0) < limits['L_min'] - 1e-9)
                    or np.any(L.max(0) > limits['L_max'] + 1e-9))
    ok = (not over_ext) and v_peak <= limits['leg_v_max'] and a_peak <= leg_a_max

    # Largest common multiplier of all factors that still fits. Leg speed,
    # acceleration and extension are close to linear in the gains for motions
    # this small, so start from the linear estimate and refine with a short
    # bracketed bisection (each fits() is one full IK pass).
    if np.all(np.abs(gains) < 1e-12):
        best = float('inf')
    else:
        ratios = [limits['leg_v_max'] / max(v_peak, 1e-9), leg_a_max / max(a_peak, 1e-9)]
        if np.any(ext_hi > 1e-9):
            ratios.append(float(np.min(np.where(ext_hi > 1e-9, (limits['L_max'] - L0) / np.maximum(ext_hi, 1e-9), np.inf))))
        if np.any(ext_lo < -1e-9):
            ratios.append(float(np.min(np.where(ext_lo < -1e-9, (L0 - limits['L_min']) / np.maximum(-ext_lo, 1e-9), np.inf))))
        est = max(min(ratios), 1e-6)
        lo, hi = 0.9 * est, 1.1 * est
        while not fits(gains * lo) and lo > 1e-6:
            hi, lo = lo, lo * 0.7
        while fits(gains * hi) and hi < 64:
            lo, hi = hi, hi * 1.3
        for _ in range(9):                      # ~0.1 % of the bracket
            mid = 0.5 * (lo + hi)
            if fits(gains * mid):
                lo = mid
            else:
                hi = mid
        best = lo

    motion = (M.T @ (poses - np.asarray(start_pose, float)).T).T     # back to ship frame
    return {
        'ok': bool(ok),
        'over_ext': over_ext,
        'ext_lo': float(ext_lo.min()), 'ext_hi': float(ext_hi.max()),
        'leg_room_lo': float((limits['L_min'] - L0).max()),   # tightest limits,
        'leg_room_hi': float((limits['L_max'] - L0).min()),   # relative to start
        'v_peak': v_peak, 'v_max': float(limits['leg_v_max']),
        'a_peak': a_peak, 'a_max': float(leg_a_max),
        'motion_peak': np.max(np.abs(motion), axis=0),
        'fit_multiplier': best,
    }
