import numpy as np

class R:
    def __init__(self,axis=1,angle=0,deg=True):
        self.axis = axis
        self.angle = angle
        self.mode = deg
        self.solve(angle)
        
    def solve(self, angle = None):
        if angle is None:
            angle = self.angle
        #Check if mode is degree or radian
        if self.mode == True:
            angle = angle*np.pi/180
        
        #Empty identity matrix
        matrix = np.eye(3)
        
        #Switchcase for axis setup
        if self.axis == 1:
            
            matrix[0,0] = 1
            matrix[0,1] = 0
            matrix[0,2] = 0
            
            matrix[1,0] = 0
            matrix[1,1] = np.cos(angle)
            matrix[1,2] = -np.sin(angle)
            
            matrix[2,0] = 0
            matrix[2,1] = np.sin(angle)
            matrix[2,2] = np.cos(angle)
        
        elif self.axis == 2:
            
            matrix[0,0] = np.cos(angle)
            matrix[0,1] = 0
            matrix[0,2] = np.sin(angle) 
            
            matrix[1,0] = 0
            matrix[1,1] = 1
            matrix[1,2] = 0
            
            matrix[2,0] = -np.sin(angle)
            matrix[2,1] = 0
            matrix[2,2] = np.cos(angle)
            
        elif self.axis == 3:
                   
            matrix[0,0] = np.cos(angle)
            matrix[0,1] = -np.sin(angle)
            matrix[0,2] = 0
            
            matrix[1,0] = np.sin(angle)
            matrix[1,1] = np.cos(angle)
            matrix[1,2] = 0
            
            matrix[2,0] = 0
            matrix[2,1] = 0
            matrix[2,2] = 1
        
        else:
            print('Invalid axis')
            return np.eye(3)
        
        return matrix
            