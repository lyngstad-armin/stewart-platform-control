#Serial Feed to platform
import serial, struct, time

class Command:
    def __init__(self,offset = 0,port='COM6'):
        self.ser = serial.Serial(port, 115200, timeout=0)
        self.OFFSET = offset
        self.command_dict = {
                                'Enable':0x10,
                                'Disable':0x11,
                                'Motor':0x12,
                            }
        self.package = [0x0000]*6
        
    def send_command(self,cmd_id):
    
#         words = self.package
#         packed = struct.pack('>6H',*words)
#         shifted = bytes([(b + self.OFFSET) & 0xFF for b in packed])
#         packet = bytes([cmd_id]) + shifted
#         assert len(packet) == 13
#         print(packet)
#         self.ser.write(packet)
#         self.package = [0x0000]*6
        
        words = self.package
        param = bytearray()
        for payload in words:
            b0 = 0x80 | ((payload >> 14) & 0x7F)
            b1 = 0x80 | ((payload >> 7) & 0x7F)
            b2 = 0x80 | (payload & 0x7F)
            param += bytes([b0,b1,b2])
        packet = bytes([cmd_id]) + bytes(param)
        assert len(packet) == 19
        self.ser.write(packet)
        self.package = [0x0000]*6
    
    def pack_on(self,data=[0,0,0,0,0,0]):
        self.package = [x | (data[i] << 15) for i, x in enumerate(self.package)]
    
    def pack_dir(self,data=[0,0,0,0,0,0]):
        datadir = list(data)
        #Because there are ghosts in the machine leg 4 has to have the opposite direction sign
        #datadir[3] = datadir[3]^1
        self.package = [x | (datadir[i] << 14) for i, x in enumerate(self.package)]
        
    def pack_speed(self,data=[0,0,0,0,0,0]):
        if max(data) > 2**14-1:
            print('Speed outside 14-bit range')
            return
        self.package = [x | (data[i]) for i, x in enumerate(self.package)]
    
    def ON(self):
        self.send_command(0x10)
    
    def OFF(self):
        self.send_command(0x11)
    
    def MOTOR(self):
        self.send_command(0x12)
        
    def print(self):
        response = self.ser.read(500)
        print(response)
        
        
       
