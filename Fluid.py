import numpy as np

class Fluid:
    
    def __init__(self,mesh,Re,Pr,Ga,Gr,IC,Da=0,Fo=0,Ma=0):
        
        self.Re = Re
        self.Pr = Pr
        self.Ga = Ga
        self.Gr = Gr
        self.Da = Da
        self.Fo = Fo
        self.Ma = Ma
        self.mesh = mesh
        
        if not type(IC['vx']) == np.ndarray:
            self.vx = float(IC['vx'])*np.ones((mesh.npoints), dtype='float')
            self.vy = float(IC['vy'])*np.ones((mesh.npoints), dtype='float')
            self.p = float(IC['p'])*np.ones((mesh.npoints_p), dtype='float')
            self.p_relax=self.p
            if mesh.mesh_kind == 'quad':
                self.T = float(IC['T'])*np.ones((mesh.npoints), dtype='float')
            if mesh.mesh_kind == 'mini':
                self.T = float(IC['T'])*np.ones((mesh.npoints_p), dtype='float')
                
            # for node in self.mesh.solid_nodes:
            #     self.vx[node] = 0
            #     self.vy[node] = 0
        else:           
            self.vx = IC['vx']
            self.vy = IC['vy']
            self.p = IC['p']
            self.p_relax=self.p
            self.T = IC['T']
            self.mesh.mesh_displacement = IC['mesh_displacement']

        self.nu_t = np.zeros((mesh.npoints), dtype='float')
        self.kappa = np.zeros((mesh.npoints), dtype='float')
        self.eps = np.zeros((mesh.npoints), dtype='float')
        self.T_mini = np.zeros((mesh.npoints), dtype='float')
        self.p_quad = np.zeros((mesh.npoints), dtype='float')

        self.vxd = np.zeros((mesh.npoints), dtype='float')
        self.vyd = np.zeros((mesh.npoints), dtype='float')
        self.Td = np.zeros((mesh.npoints), dtype='float')
        self.kappad = np.zeros((mesh.npoints), dtype='float')
        self.epsd = np.zeros((mesh.npoints), dtype='float')
        
        self.FSIForces = np.zeros((mesh.npoints,2), dtype='float')
        self.Nu_s = np.zeros((mesh.npoints), dtype='float')
        