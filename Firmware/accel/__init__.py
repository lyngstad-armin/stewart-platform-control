#Stepper Accel Library
from machine import Pin, PWM
#import time

#Stepper library that enables acceleration without blocking main script
class stacy:
    def __init__(self,step_pin,dir_pin,SPSA = 0):
    
        self.PWM = PWM(Pin(step_pin),freq = 100, duty_ns=40000)
        self.PWM.deinit()
         
        self.DIR = Pin(dir_pin, Pin.OUT)
        self.DIR_VALUE = 0
        
        self.SPSA = SPSA
        
        self.motor_active = False
                    
    #Set Speed
    def speed(self, sps):
        if sps < 11:
            self.stop()
            return
        self.SPSA = sps
        if self.motor_active:
            self.PWM.freq(self.SPSA)
            self.PWM.duty_ns(40000)   # rp2: freq() alone corrupts duty, must reset every time
        else:
            self.run(self.DIR_VALUE)

    def run(self, d):
        if d == -1:
            d = 0
        self.DIR_VALUE = d
        self.DIR.value(self.DIR_VALUE)
        if not self.motor_active:
            if self.SPSA > 11:
                self.PWM.init(freq=self.SPSA, duty_ns=40000)  # only on first start
                self.motor_active = True

    # Set direction AND speed in one call, DIR pin first. speed() followed
    # by run() starts the PWM with the PREVIOUS direction when the motor is
    # stopped (speed() calls run(self.DIR_VALUE) before the new direction
    # is known), so a reversal from standstill emitted step(s) the wrong way.
    def drive(self, sps, d):
        if sps < 11:
            self.stop()
            return
        self.DIR_VALUE = 1 if d == 1 else 0
        self.DIR.value(self.DIR_VALUE)      # direction settles before any step edge
        self.SPSA = sps
        if self.motor_active:
            self.PWM.freq(self.SPSA)
            self.PWM.duty_ns(40000)   # rp2: freq() alone corrupts duty, must reset every time
        else:
            self.PWM.init(freq=self.SPSA, duty_ns=40000)
            self.motor_active = True

    def stop(self):
        self.PWM.deinit()
        self.motor_active = False
