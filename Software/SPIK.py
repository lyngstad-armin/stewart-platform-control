import numpy as np


#Skews a 3x1 matrix to a 3x3 matrix
def skew(matrix):
    a = matrix[0]
    b = matrix[1]
    c = matrix[2]
    
    skewed = np.zeros((3,3))
    
    skewed[1,2] = -a
    skewed[2,1] = a
    
    skewed[0,2] = b
    skewed[2,0] = -b
    
    skewed[0,1] = -c
    skewed[1,0] = c
    
    return skewed
    
    
class Joints:
    def __init__(self,nleg=6,radius=150,fleet=10,height=0, offset = 0):
        self.num_leg = nleg
        self.radius = radius
        self.fleet = fleet
        self.height = height
        self.offset = offset
        
        self.joints = np.zeros([self.num_leg,3])
        
    def R(self,angle):
        #Planar rotation matrix
        angle = angle*np.pi/180
        R2 = np.zeros((2,2))
        R2[0,0] = np.cos(angle)
        R2[1,1] = np.cos(angle)
        R2[0,1] = -np.sin(angle)
        R2[1,0] = np.sin(angle)
        return R2    
        
    def create(self):
        #Generate each base joint cartesian coordinate
        index = 0
        for i in range(self.num_leg):
            
            
            #Offset fleet for pairs
            if i % 2 == 0:
                fleet = self.fleet
            elif i % 2 == 1:
                fleet = -self.fleet
                index += 1
                
            #Get Planar Rotation Matrix
            R2 = self.R(self.offset + index*120 + fleet)
            
            #Assign values
            position = R2 @ np.array([self.radius, 0])
            self.joints[i] = np.array([position[0],position[1],self.height])
            
        return self.joints
    

class StewartPlatform:
    def __init__(self,base,end,joint_height=0):
        self.base = base
        self.end = end
        self.joint_height = joint_height
        self.relative_end = [0]*len(self.base)
        
        for i in range(len(self.base)):
            x,y,z = self.end[i]
            self.relative_end[i] = np.array([[x],[y],[0]])
            
        self.centroid = np.mean(self.end,axis=0)
        
        self.height = self.end[0][2] + self.joint_height
        
        self.leg_vector = [0]*len(self.base)
        self.leg_length = [0]*len(self.base)
        self.unit_vector = [0]*len(self.base)
        self.joint_world = [0]*len(self.base)
        self.reciprocal = [0]*len(self.base)
        self.velocities = [0]*len(self.base)
    
    def E(self,translation,R):
        #Apply full frame connection matrix
        T = np.eye(4)
        T[:3,:3] = R
        T[:3,3] = translation
        return T
    
    def position(self,translation,R):
        T = self.E(translation,R)
        legs = np.zeros(len(self.base))
        height = np.array([[0],[0],[self.height]]).reshape(1,3)
        height = np.squeeze(height)
        for i in range(len(self.base)):
            #Apply E-matrix to each leg
            joint_end = np.append(self.relative_end[i],1)
            joint_world = (T  @ joint_end)
            self.joint_world[i] = joint_world[:3] + height
            #Calculate length from base joint to transform of joint
            self.leg_vector[i] = self.joint_world[i] - self.base[(i+1) % len(self.base)]
            #Calcualte length of each leg
            self.leg_length[i] = np.linalg.norm(self.leg_vector[i])
        return np.array(self.leg_length).copy()
    
    def velocity(self,q):
        x = q[:3]
        w = q[3:6]
        for i in range(len(self.base)):
            #Calcualte unit vectors for each leg
            self.unit_vector[i] = self.leg_vector[i] / self.leg_length[i]
            #Calculate vector from centroid to joint in world position
            self.reciprocal[i] = self.joint_world[i] - self.centroid
            #Skew the vector
            self.reciprocal[i] = skew(self.reciprocal[i]).T
            #Create output velocities
            self.velocities[i] = self.unit_vector[i].T @ (x + self.reciprocal[i] @ w)    
        return np.array(self.velocities).copy()



    #to be removed, displays a single frame of current position
    def initpreview(self):
        import matplotlib.pyplot as plt
        self.fig = plt.figure(figsize=(5,5))
        self.ax1 = self.fig.add_subplot(1,1,1,projection='3d')
        self.ax1.view_init(elev=30,azim=30,roll=0)
        self.lim = 140
        #plt.ion()
        #plt.show()
        
    def preview(self):
        import matplotlib.pyplot as plt
        #plt.cla()
        self.centroid = np.mean(self.joint_world,axis=0)
        
        for i in range(len(self.base)):
            #Plot end_effector joints
            x,y,z = self.joint_world[i][0],self.joint_world[i][1],self.joint_world[i][2]
            self.ax1.scatter(x,y,z,color='red')
            
            #Plot base joints
            x1,y1,z1 = self.base[i][0],self.base[i][1],self.base[i][2]
            self.ax1.scatter(x1,y1,z1,color='green')
        
        #debug for single leg tracking
        xd,yd,zd = self.joint_world[-1][0],self.joint_world[-1][1],self.joint_world[-1][2]
        xg,yg,zg = self.base[0][0],self.base[0][1],self.base[0][2]
        self.ax1.scatter(xd,yd,zd,'orange')
        self.ax1.scatter(xg,yg,zg,'orange')
        
        #Plot leg lines
        n = len(self.base)
        pair_colors = ['red','green','blue','orange','purple','brown']
        for i in range(n):
            b = self.base[(i+1) % n]      # same pairing as position()
            t = self.joint_world[i]
            self.ax1.plot([b[0], t[0]],
                          [b[1], t[1]],
                          [b[2], t[2]],
                          color=pair_colors[(i // 2) % len(pair_colors)],
                          linewidth=1.5)
        
            
        #Plot end-effector centroid
        x2,y2,z2 = self.centroid
        self.ax1.scatter(x2,y2,z2)
        
        #Prepare for preview
        self.ax1.set_aspect('equal')
        self.ax1.set_xlim([-2*self.lim,2*self.lim])
        self.ax1.set_ylim([-2*self.lim,2*self.lim])
        self.ax1.set_zlim([0,3*self.lim])
        #plt.draw()
        plt.show()

    def pv(self):
        self.initpreview()
        self.preview()
# Debug code
# base_joints = Joints(height=0).create()
# end_joints = Joints(height=280,offset=60).create()
# platform = StewartPlatform(base_joints,end_joints)
# print(platform.position(np.array([0,0,0]),np.eye(3)))
# print(platform.velocity(np.array([0,0,0,0,0,0])))
# platform.initpreview()
# platform.preview()


'''
R1 = np.array([[1,0,0],[0,1,0],[0,0,1]])
base = Joints(height=0, fleet=36.06/2, radius=161.5, offset=-30).create()
end = Joints(height = 166.9, fleet=32.3/2, radius=108, offset=30).create()
Platform = StewartPlatform(base, end, joint_height=0)
Platform.position([0,0,20],R1)
Platform.initpreview()
Platform.preview()
pi = np.pi
R1 = np.array([[np.cos(pi/8),-np.sin(pi/8),0],[np.sin(pi/8),np.cos(pi/8),0],[0,0,1]])
Platform.position([0,0,20],R1)
Platform.pv()
'''