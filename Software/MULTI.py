#Multiaxis

import TRAJ as SC
import numpy as np

class MultiAxisTrajectory:

    
    def __init__(self, axis_params):
        """axis_params : list of 6 dicts, each with keys d, v_max, a_max, j_max"""
        self.axes = [SC.SCurve(**params) for params in axis_params]
        self.axis_params = axis_params
        
    def sample(self, t):
        results = [axis.sample(t) for axis in self.axes]
        pos = np.array([r[0] for r in results])
        vel = np.array([r[1] for r in results])
        acc = np.array([r[2] for r in results])
        return pos, vel, acc
    
    @property
    def total_duration(self):
        return max(axis.phasetotal[-1] for axis in self.axes)
    
    def sync(self):
        T_sync = max(c.phasetotal[-1] for c in self.axes)
        
        synced_axes = []
        for axis, p in zip(self.axes, self.axis_params):
            d = p['d']
            
            if d == 0:
                synced_axes.append(axis)  # already at rest, nothing to synchronize
                continue
            
            v_max_base = axis.v_max
            a_max = axis.a_max
            j_max = axis.j_max
            
            lo, hi = 1e-6, 1.0
            for _ in range(40):
                mid = (lo + hi) / 2
                trial = SC.SCurve(d, v_max=v_max_base*mid, a_max=a_max, j_max=j_max)
                if trial.phasetotal[-1] > T_sync:
                    lo = mid
                else:
                    hi = mid
            
            synced_axes.append(trial)
        
        self.axes = synced_axes
        return T_sync






# # Two axes: one short move, one long move, same v_max/a_max/j_max
# params = [
#     {'d': 5,  'v_max': 1, 'a_max': 1, 'j_max': 0.5},   # should finish quickly
#     {'d': 50, 'v_max': 3, 'a_max': 1, 'j_max': 0.5},   # should take much longer
# ]
# 
# traj = MultiAxisTrajectory(params)
# 
# print("Before sync:")
# for i, axis in enumerate(traj.axes):
#     print(f"  axis {i}: duration = {axis.phasetotal[-1]:.4f}")
# 
# T_sync = traj.sync()
# 
# print(f"\nT_sync = {T_sync:.4f}")
# print("After sync:")
# for i, axis in enumerate(traj.axes):
#     print(f"  axis {i}: duration = {axis.phasetotal[-1]:.4f}")