import numpy as np
import bisect

class SCurve:
    def __init__(self,d,v_max=19.3,a_max=65,j_max=220):
        
        self.sign = 1 if d >= 0 else -1
        d = abs(d)
        
        self.v_max = v_max
        self.a_max = a_max
        self.j_max = j_max
        
        
        if d == 0:
            self.phasetime = [0,0,0,0,0,0,0]
            self.phasetotal = [0,0,0,0,0,0,0]
            self.phase_j_state = [0,0,0,0,0,0,0]
            self.phase_a_state = [0,0,0,0,0,0,0]
            self.phase_v_state = [0,0,0,0,0,0,0]
            self.phase_p_state = [0,0,0,0,0,0,0,0]
            return
        
        
        #Phase 1, time
        time1 = a_max / j_max
        
        #Phase 1, deltaV
        deltav1 = 0.5 * a_max * time1
        
        #Phase 2, time
        time2 = (v_max - 2*deltav1) / a_max
        
        no_plateau_resolved = False

        if 2*deltav1 > v_max:
            t1_sub = np.sqrt(v_max/j_max)
            a_peak = j_max * t1_sub
            d_half_subA = v_max * t1_sub
            
            if d_half_subA <= d/2:
                time1 = t1_sub
                a_max = a_peak
                time2 = 0
                deltav1 = 0.5 * a_max * time1
                # time4 still needs solving — fall through to generic block below
            else:
                time1 = (d / (2*j_max))**(1/3)
                v_max = j_max * time1**2
                a_max = j_max * time1
                time2 = 0
                time4 = 0
                deltav1 = 0.5 * a_max * time1
                no_plateau_resolved = True   # fully determined, skip everything below

        if not no_plateau_resolved:
            distance1 = (j_max*time1**3)/6
            distance2 = (a_max*time2**2)/2 + deltav1*time2
            distance3 = (v_max-deltav1)*time1 + (deltav1*time1 - distance1)
            d_accel = distance1 + distance2 + distance3
            time4 = (d - 2*d_accel) / v_max
            
            if time4 < 0:
                A = 0.5 * a_max
                B = deltav1 + a_max * time1
                C = 2 * deltav1 * time1 - d / 2
                discriminant = B**2 - 4*A*C
                if discriminant < 0:
                    raise ValueError('Discrim?')
                time2 = (-B + np.sqrt(discriminant)) / (2*A)
                if time2 < 0:
                    # Too short to reach a_max at all (was: raise ValueError('Huh'),
                    # e.g. X moves of ~0.5-12.5 mm with the default limits).
                    # Pure jerk-limited profile: same formulas as sub-case B above.
                    time1 = (d / (2*j_max))**(1/3)
                    v_max = j_max * time1**2
                    a_max = j_max * time1
                    deltav1 = 0.5 * a_max * time1
                    time2 = 0.0
                    time4 = 0.0
                    distance1 = (j_max*time1**3)/6
                    distance2 = 0.0
                    distance3 = v_max*time1 - distance1
                    d_accel = distance1 + distance2 + distance3
                else:
                    time4 = 0.0
                    v_max = 2*deltav1 + a_max*time2
                    distance2 = (a_max*time2**2)/2 + deltav1*time2
                    distance3 = v_max*time1 - distance1
                    d_accel = distance1 + distance2 + distance3
        else:
            # Sub-case B already fully determined: recompute distances once, consistently
            distance1 = (j_max*time1**3)/6
            distance2 = 0
            distance3 = v_max*time1 - distance1
            d_accel = distance1 + distance2 + distance3
            
            
        #Helpers for phaselookup and data
            
        #Duration of each phase
        self.phasetime = [time1,time2,time1,time4,time1,time2,time1]
        #Local time of each phase
        self.phasetotal = [0]*7
        for i in range(7):
            self.phasetotal[i] = sum(self.phasetime[:i+1])
        #Start value map of each phase
        self.phase_j_state = [j_max,0,-j_max,0,-j_max,0,j_max]
        self.phase_a_state = [0,a_max,a_max,0,0,-a_max,-a_max,0]
        self.phase_v_state = [0,deltav1,v_max-deltav1,v_max,v_max,v_max-deltav1,deltav1,0]
        self.phase_p_state = [0,distance1,distance1+distance2,d_accel,d_accel+v_max*time4,d_accel+v_max*time4 + distance3,d_accel+v_max*time4 + distance3 + distance2,d]
        
        
    def sample(self,t):
        
        #Return end values if time is outside operating envelope
        if t <= 0:
            return self.sign*self.phase_p_state[0], self.sign*self.phase_v_state[0], self.sign*self.phase_a_state[0]
        elif t >= self.phasetotal[-1]:
            return self.sign*self.phase_p_state[-1], self.sign*self.phase_v_state[-1], self.sign*self.phase_a_state[-1] 
        
        phase = bisect.bisect_right(self.phasetotal,t)
        local_time = t if phase == 0 else t - self.phasetotal[phase-1]
        
        a0 = self.phase_a_state[phase]
        v0 = self.phase_v_state[phase]
        p0 = self.phase_p_state[phase]
        j = self.phase_j_state[phase]
        
        a = a0 + j*local_time
        v = v0 + a0*local_time + 0.5*j*local_time**2
        p = p0 + v0*local_time + 0.5*a0*local_time**2 + (j*local_time**3)/6
        
        return self.sign*p,self.sign*v,self.sign*a
