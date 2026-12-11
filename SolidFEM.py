import numpy as np
from timeit import default_timer as timer
import scipy as sp
from scipy.sparse import lil_matrix, csr_matrix, csc_matrix, coo_matrix, dok_matrix
import scipy.linalg  
import scipy.sparse.linalg 
import Elements
import sys
if sys.platform != "win32":
    from petsc4py import PETSc

class FEM:
    
    @classmethod
    def set_parameters(cls, mesh, BC, IC, h, E, dt, rho, nu, gamma, beta, g=[0,0], Fr=1.0, relax=True,p_relax=False):
        
        cls.E = E
        cls.rho = rho
        cls.Fr = Fr
        cls.mesh = mesh
        cls.g = np.array(cls.mesh.npoints*g)
        cls.nu = nu
        cls.BC = BC
        cls.IC = IC
        cls.h = h
        cls.dt = dt
        cls.robin = False
        cls.alpha = 0.5
        cls.relax = relax
        cls.p_relax = p_relax

        cls.gamma = gamma
        cls.beta = beta
        # cls.beta = ((2.0*cls.gamma + 1.0)**2)/16.0


        
        cls.D = (E/(1.0-nu**2))*np.array([[1.0,   nu,  0.0],
                                      [nu,  1.0,   0.0],
                                      [0.0,   0.0,   (1.0-nu)/2.0]])
        
        cls.D = (E*(1.0-nu)/((1.0+nu)*(1.0-2.0*nu)))*np.array([[1.0,   nu/(1.0-nu),  0.0],
                                                                [nu/(1.0-nu),  1.0,   0.0],
                                                                [0.0,   0.0,   (1.0-2.0*nu)/(2.0*(1.0-nu))]])
        
        
        cls.sigma = np.zeros((cls.mesh.npoints,3), dtype='float')
        cls.PK_stress = np.zeros((cls.mesh.npoints,3), dtype='float')
        cls.PK_stress_vect = np.zeros((3*cls.mesh.npoints), dtype='float')
        cls.sigma_x = np.zeros((cls.mesh.npoints), dtype='float')
        cls.PK_stress_x = np.zeros((cls.mesh.npoints), dtype='float')
        cls.sigma_y = np.zeros((cls.mesh.npoints), dtype='float')
        cls.PK_stress_y = np.zeros((cls.mesh.npoints), dtype='float')       
        cls.tau_xy = np.zeros((cls.mesh.npoints), dtype='float')
        cls.PK_stress_xy = np.zeros((cls.mesh.npoints), dtype='float')
        cls.sigma_VM = np.zeros((cls.mesh.npoints), dtype='float')
                                
        cls.X_orig = cls.mesh.X.copy()
        cls.Y_orig = cls.mesh.Y.copy()
        
        cls.mesh.X_orig = cls.mesh.X.copy()
        cls.mesh.Y_orig = cls.mesh.Y.copy()
        
        cls.calc_dof()
        cls.u_w = np.zeros((2*cls.mesh.npoints), dtype = 'float')
        cls.u_prime_x = np.zeros((cls.mesh.npoints), dtype = 'float')
        cls.u_prime_y = np.zeros((cls.mesh.npoints), dtype = 'float')
        
        cls.set_IC()
        
        cls.int_i = 0 #internal count of iteration
    
    @classmethod   
    def set_IC(cls):
        cls.u = np.zeros((2*cls.mesh.npoints), dtype='float')
        cls.ux = np.zeros((cls.mesh.npoints), dtype='float')
        cls.uy = np.zeros((cls.mesh.npoints), dtype='float')
        cls.ux_minus = np.zeros((cls.mesh.npoints), dtype='float')
        cls.uy_minus = np.zeros((cls.mesh.npoints), dtype='float')
        cls.ux_relax = np.zeros((cls.mesh.npoints), dtype='float')
        cls.u_relax = np.zeros((2*cls.mesh.npoints), dtype='float')
        cls.uy_relax = np.zeros((cls.mesh.npoints), dtype='float')
        cls.vx_relax = np.zeros((cls.mesh.npoints), dtype='float')
        cls.vy_relax = np.zeros((cls.mesh.npoints), dtype='float')
        cls.u_prime_relax = np.zeros((2*cls.mesh.npoints), dtype='float')
        cls.u_prime = np.zeros((2*cls.mesh.npoints), dtype='float')
        cls.u_prime_minus = np.zeros((2*cls.mesh.npoints), dtype='float')
        cls.u_doubleprime = np.zeros((2*cls.mesh.npoints), dtype='float')
        cls.u_doubleprime_minus = np.zeros((2*cls.mesh.npoints), dtype='float')
        cls.forces = np.zeros((2*cls.mesh.npoints), dtype='float')
        if not cls.IC == None:
            if type(cls.IC['u']) == np.ndarray:
               cls.mesh.X = cls.IC['solidmesh_X']
               cls.mesh.Y = cls.IC['solidmesh_Y']
               cls.X = cls.IC['solidmesh_X']
               cls.Y = cls.IC['solidmesh_Y']
               cls.ux = cls.IC['u'][:,0]
               cls.uy = cls.IC['u'][:,1]
               for k in range (len(cls.ux)):
                   cls.u[2*k] = cls.ux[k]
                   cls.u_prime[2*k] = cls.IC['u_prime'][k,0]
                   cls.u_prime_minus[2*k] = cls.IC['u_prime'][k,0]
                   cls.u_doubleprime[2*k] = cls.IC['u_doubleprime'][k,0]
                   cls.u_doubleprime_minus[2*k] = cls.IC['u_doubleprime'][k,0]
                   
                   cls.u[2*k + 1] = cls.uy[k]
                   cls.u_prime[2*k + 1] = cls.IC['u_prime'][k,1]
                   cls.u_prime_minus[2*k + 1] = cls.IC['u_prime'][k,1]
                   cls.u_doubleprime[2*k + 1] = cls.IC['u_doubleprime'][k,1]
                   cls.u_doubleprime_minus[2*k + 1] = cls.IC['u_doubleprime'][k,1]
               cls.u_relax = cls.u
    @classmethod   
    def build_quad_GQHE(cls):
        cls.K = lil_matrix( (2*cls.mesh.npoints,2*cls.mesh.npoints),dtype='float' )
        cls.M = lil_matrix( (2*cls.mesh.npoints,2*cls.mesh.npoints),dtype='float' )
        cls.Mb = lil_matrix( (2*cls.mesh.npoints,2*cls.mesh.npoints),dtype='float' )
        
        #matrices for strain calculation
        cls.Ms = lil_matrix( (cls.mesh.npoints,cls.mesh.npoints),dtype='float' ) 
        cls.Gxs = lil_matrix( (cls.mesh.npoints,cls.mesh.npoints),dtype='float' )
        cls.Gys = lil_matrix( (cls.mesh.npoints,cls.mesh.npoints),dtype='float' )
        
        #vector for stress calculation
        cls.Res_stress = np.zeros((2*cls.mesh.npoints),dtype='float' ) 
        
        quad = Elements.Quad(cls.mesh.X_orig,cls.mesh.Y_orig)
        
        for e in range(0,cls.mesh.ne):
            v1,v2,v3,v4,v5,v6 = cls.mesh.IEN[e]
            quad.getMSolidHE([v1,v2,v3,v4,v5,v6],cls.D,cls.ux,cls.uy,cls.PK_stress)
            quad.getM([v1,v2,v3,v4,v5,v6])
            k_elem = quad.k_solid
            m_elem = quad.mass_solid
            m_strain = quad.mass
            gradx_strain = quad.gvx
            grady_strain = quad.gvy
            m_stress = quad.mass_stress
            res_stress = quad.res_stress
            
            k=0
            IENgdl_e = np.zeros((12), dtype='int')
            for i in range (len(cls.mesh.IEN[e])):
                IENgdl_e[k] = 2*cls.mesh.IEN[e,i]
                IENgdl_e[k+1] = 2*cls.mesh.IEN[e,i]+1
                k+=2
            for ilocal in range(0,12):
                  iglobal = IENgdl_e[ilocal]
                  for jlocal in range(0,12):
                      jglobal = IENgdl_e[jlocal]
            
                      cls.K[iglobal,jglobal] = cls.K[iglobal,jglobal] + k_elem[ilocal,jlocal]                     
                      cls.M[iglobal,jglobal] = cls.M[iglobal,jglobal] + m_elem[ilocal,jlocal]
                  cls.Res_stress[iglobal] = cls.Res_stress[iglobal] + res_stress[ilocal]
                      
            #Strain matrices calculation
            for ilocal in range(0,6):
                  iglobal_s = cls.mesh.IEN[e,ilocal]
                  for jlocal in range(0,6):
                      jglobal_s = cls.mesh.IEN[e,jlocal]
                      cls.Ms[iglobal_s,jglobal_s] = cls.Ms[iglobal_s,jglobal_s] + m_strain[ilocal,jlocal]
                      cls.Gxs[iglobal_s,jglobal_s] = cls.Gxs[iglobal_s,jglobal_s] + gradx_strain[ilocal,jlocal]
                      cls.Gys[iglobal_s,jglobal_s] = cls.Gys[iglobal_s,jglobal_s] + grady_strain[ilocal,jlocal]
            
            #Stress matrices calculation
            # k=0
            # IENgdl_col_e = np.zeros((18), dtype='int')
            # for i in range (len(cls.mesh.IEN[e])):
            #     IENgdl_col_e[k] = 2*cls.mesh.IEN[e,i]
            #     IENgdl_col_e[k+1] = 2*cls.mesh.IEN[e,i]+1
            #     IENgdl_col_e[k+2] = 2*cls.mesh.IEN[e,i]+2
            #     k+=3
            # k=0
            # IENgdl_row_e = np.zeros((12), dtype='int')
            # for i in range (len(cls.mesh.IEN[e])):
            #     IENgdl_row_e[k] = 2*cls.mesh.IEN[e,i]
            #     IENgdl_row_e[k+1] = 2*cls.mesh.IEN[e,i]+1
            #     k+=2
            
            # for ilocal in range(0,12):
            #       iglobal = IENgdl_row_e[ilocal]
            #       for jlocal in range(0,18):
            #           jglobal = IENgdl_col_e[jlocal]
            
            #           cls.M_stress[iglobal,jglobal] = cls.M_stress[iglobal,jglobal] + m_stress[ilocal,jlocal]                     
                      
        
        for e in range(0,len(cls.mesh.IENbound)):
            for bound in cls.BC:
                if (np.array(cls.BC[bound][2] != 'None').any() or np.array(cls.BC[bound][3] != 'None').any())  and all(np.in1d(cls.mesh.IENbound[e,:],cls.mesh.bound_dict[bound])):
                    v1,v2,v3 = cls.mesh.IENbound[e]
                    
                    L1 = ((cls.mesh.X_orig[v1] - cls.mesh.X_orig[v3])**2 + (cls.mesh.Y_orig[v1] - cls.mesh.Y_orig[v3])**2)**0.5
                    L2 = ((cls.mesh.X_orig[v3] - cls.mesh.X_orig[v2])**2 + (cls.mesh.Y_orig[v3] - cls.mesh.Y_orig[v2])**2)**0.5
                    L = L1 + L2
                    
                    Mbe = (L/30)*np.array([
                                            [ 4, 0,-1, 0, 2, 0],
                                            [ 0, 4, 0,-1, 0, 2],
                                            [-1, 0, 4, 0, 2, 0],
                                            [ 0,-1, 0, 4, 0, 2],
                                            [ 2, 0, 2, 0,16, 0],
                                            [ 0, 2, 0, 2, 0,16]
                                        ])
                    
                    for ilocal in range(0,3):
                          iglobal_x = 2*cls.mesh.IENbound[e,ilocal]
                          iglobal_y = 2*cls.mesh.IENbound[e,ilocal]+1
                          for jlocal in range(0,3):
                              jglobal_x = 2*cls.mesh.IENbound[e,jlocal]
                              jglobal_y = 2*cls.mesh.IENbound[e,jlocal]+1
                              
                              cls.Mb[iglobal_x,jglobal_x] = cls.Mb[iglobal_x,jglobal_x] + Mbe[2*ilocal,2*jlocal]
                              cls.Mb[iglobal_x,jglobal_y] = cls.Mb[iglobal_x,jglobal_y] + Mbe[2*ilocal,2*jlocal+1]
                              cls.Mb[iglobal_y,jglobal_y] = cls.Mb[iglobal_y,jglobal_y] + Mbe[2*ilocal+1,2*jlocal+1]
                              cls.Mb[iglobal_y,jglobal_x] = cls.Mb[iglobal_y,jglobal_x] + Mbe[2*ilocal+1,2*jlocal]
    @classmethod   
    def build_quad_GQ(cls):
        cls.K = lil_matrix( (2*cls.mesh.npoints,2*cls.mesh.npoints),dtype='float' )
        cls.M = lil_matrix( (2*cls.mesh.npoints,2*cls.mesh.npoints),dtype='float' )
        cls.Mb = lil_matrix( (2*cls.mesh.npoints,2*cls.mesh.npoints),dtype='float' )
        
        #matrices for stress calculation
        cls.Ms = lil_matrix( (cls.mesh.npoints,cls.mesh.npoints),dtype='float' ) 
        cls.Gxs = lil_matrix( (cls.mesh.npoints,cls.mesh.npoints),dtype='float' )
        cls.Gys = lil_matrix( (cls.mesh.npoints,cls.mesh.npoints),dtype='float' )
        
        quad = Elements.Quad(cls.mesh.X_orig,cls.mesh.Y_orig)
        
        for e in range(0,cls.mesh.ne):
            v1,v2,v3,v4,v5,v6 = cls.mesh.IEN[e]
            quad.getMSolid([v1,v2,v3,v4,v5,v6],cls.D)
            quad.getM([v1,v2,v3,v4,v5,v6])
            k_elem = quad.k_solid
            m_elem = quad.mass_solid
            m_stress = quad.mass
            gradx_stress = quad.gvx
            grady_stress = quad.gvy
            
            k=0
            IENgdl_e = np.zeros((12), dtype='int')
            for i in range (len(cls.mesh.IEN[e])):
                IENgdl_e[k] = 2*cls.mesh.IEN[e,i]
                IENgdl_e[k+1] = 2*cls.mesh.IEN[e,i]+1
                k+=2
            for ilocal in range(0,12):
                  iglobal = IENgdl_e[ilocal]
                  for jlocal in range(0,12):
                      jglobal = IENgdl_e[jlocal]
            
                      cls.K[iglobal,jglobal] = cls.K[iglobal,jglobal] + k_elem[ilocal,jlocal]                     
                      cls.M[iglobal,jglobal] = cls.M[iglobal,jglobal] + m_elem[ilocal,jlocal]
                      
            #Strain matrices calculation
            for ilocal in range(0,6):
                  iglobal_s = cls.mesh.IEN[e,ilocal]
                  for jlocal in range(0,6):
                      jglobal_s = cls.mesh.IEN[e,jlocal]
                      cls.Ms[iglobal_s,jglobal_s] = cls.Ms[iglobal_s,jglobal_s] + m_stress[ilocal,jlocal]
                      cls.Gxs[iglobal_s,jglobal_s] = cls.Gxs[iglobal_s,jglobal_s] + gradx_stress[ilocal,jlocal]
                      cls.Gys[iglobal_s,jglobal_s] = cls.Gys[iglobal_s,jglobal_s] + grady_stress[ilocal,jlocal]

        for e in range(0,len(cls.mesh.IENbound)):
            for bound in cls.BC:
                if (np.array(cls.BC[bound][2] != 'None').any() or np.array(cls.BC[bound][3] != 'None').any())  and all(np.in1d(cls.mesh.IENbound[e,:],cls.mesh.bound_dict[bound])):
                    v1,v2,v3 = cls.mesh.IENbound[e]
                    
                    L1 = ((cls.mesh.X_orig[v1] - cls.mesh.X_orig[v3])**2 + (cls.mesh.Y_orig[v1] - cls.mesh.Y_orig[v3])**2)**0.5
                    L2 = ((cls.mesh.X_orig[v3] - cls.mesh.X_orig[v2])**2 + (cls.mesh.Y_orig[v3] - cls.mesh.Y_orig[v2])**2)**0.5
                    L = L1 + L2
                    
                    Mbe = (L/30)*np.array([
                                            [ 4, 0,-1, 0, 2, 0],
                                            [ 0, 4, 0,-1, 0, 2],
                                            [-1, 0, 4, 0, 2, 0],
                                            [ 0,-1, 0, 4, 0, 2],
                                            [ 2, 0, 2, 0,16, 0],
                                            [ 0, 2, 0, 2, 0,16]
                                        ])
                    
                    for ilocal in range(0,3):
                          iglobal_x = 2*cls.mesh.IENbound[e,ilocal]
                          iglobal_y = 2*cls.mesh.IENbound[e,ilocal]+1
                          for jlocal in range(0,3):
                              jglobal_x = 2*cls.mesh.IENbound[e,jlocal]
                              jglobal_y = 2*cls.mesh.IENbound[e,jlocal]+1
                              
                              cls.Mb[iglobal_x,jglobal_x] = cls.Mb[iglobal_x,jglobal_x] + Mbe[2*ilocal,2*jlocal]
                              cls.Mb[iglobal_x,jglobal_y] = cls.Mb[iglobal_x,jglobal_y] + Mbe[2*ilocal,2*jlocal+1]
                              cls.Mb[iglobal_y,jglobal_y] = cls.Mb[iglobal_y,jglobal_y] + Mbe[2*ilocal+1,2*jlocal+1]
                              cls.Mb[iglobal_y,jglobal_x] = cls.Mb[iglobal_y,jglobal_x] + Mbe[2*ilocal+1,2*jlocal]        
                      
    @classmethod   
    def build_blocks(cls, HE = False):
        
        if cls.robin:
            cls.A = cls.h*cls.K.tocsr() + cls.rho*cls.h*cls.M.tocsr()/(cls.beta*cls.dt**2) + (cls.alpha*cls.gamma/(cls.beta*cls.dt))*cls.h*cls.Mb
        # cls.A = cls.h*cls.K.tocsr() + cls.rho*cls.h*cls.M.tocsr()/(cls.dt**2)
        else:
            cls.A = cls.h*cls.K.tocsr() + cls.rho*cls.h*cls.M.tocsr()/(cls.beta*cls.dt**2)
        if HE:
            cls.b = np.zeros((2*cls.mesh.npoints), dtype='float') 
        else:
            cls.b = sp.sparse.csr_matrix.dot(cls.rho*cls.h*cls.M.tocsr(),cls.u_minus/(cls.beta*cls.dt**2) + cls.u_prime_minus/(cls.beta*cls.dt) + (1.0/(2.0*cls.beta)-1.0)*cls.u_doubleprime_minus + (1.0/cls.Fr**2)*cls.g)
            # cls.b = sp.sparse.csr_matrix.dot(cls.rho*cls.h*cls.M.tocsr(),cls.u/cls.dt**2 + cls.u_prime/cls.dt)
        
        
    @classmethod   
    def build_blocks_static(cls, HE = False):
        
        cls.A = cls.h*cls.K.tocsr()
        
        if HE:
           cls.b = np.zeros((2*cls.mesh.npoints), dtype='float') 
        else:
           cls.b = sp.sparse.csr_matrix.dot(cls.rho*cls.h*cls.M.tocsr(), (1.0/cls.Fr**2)*cls.g) #np.zeros((2*cls.mesh.npoints), dtype='float') 
    
    @classmethod   
    def calc_bound_force(cls, refconfig_force = True):
        
        if not refconfig_force:
        #Calculate mass matrix in the boundary if the force is in the updated (deformed) reference
            cls.Mb = lil_matrix( (2*cls.mesh.npoints,2*cls.mesh.npoints),dtype='float' )
            for e in range(0,len(cls.mesh.IENbound)):
                for bound in cls.BC:
                    if (np.array(cls.BC[bound][2] != 'None').any() or np.array(cls.BC[bound][3] != 'None').any())  and all(np.in1d(cls.mesh.IENbound[e,:],cls.mesh.bound_dict[bound])):
                        v1,v2,v3 = cls.mesh.IENbound[e]
                        
                        L1 = ((cls.mesh.X[v1] - cls.mesh.X[v3])**2 + (cls.mesh.Y[v1] - cls.mesh.Y[v3])**2)**0.5
                        L2 = ((cls.mesh.X[v3] - cls.mesh.X[v2])**2 + (cls.mesh.Y[v3] - cls.mesh.Y[v2])**2)**0.5
                        L = L1 + L2
                        
                        Mbe = (L/30)*np.array([
                                                [ 4, 0,-1, 0, 2, 0],
                                                [ 0, 4, 0,-1, 0, 2],
                                                [-1, 0, 4, 0, 2, 0],
                                                [ 0,-1, 0, 4, 0, 2],
                                                [ 2, 0, 2, 0,16, 0],
                                                [ 0, 2, 0, 2, 0,16]
                                            ])
                        
                        for ilocal in range(0,3):
                              iglobal_x = 2*cls.mesh.IENbound[e,ilocal]
                              iglobal_y = 2*cls.mesh.IENbound[e,ilocal]+1
                              for jlocal in range(0,3):
                                  jglobal_x = 2*cls.mesh.IENbound[e,jlocal]
                                  jglobal_y = 2*cls.mesh.IENbound[e,jlocal]+1
                                  
                                  cls.Mb[iglobal_x,jglobal_x] = cls.Mb[iglobal_x,jglobal_x] + Mbe[2*ilocal,2*jlocal]
                                  cls.Mb[iglobal_x,jglobal_y] = cls.Mb[iglobal_x,jglobal_y] + Mbe[2*ilocal,2*jlocal+1]
                                  cls.Mb[iglobal_y,jglobal_y] = cls.Mb[iglobal_y,jglobal_y] + Mbe[2*ilocal+1,2*jlocal+1]
                                  cls.Mb[iglobal_y,jglobal_x] = cls.Mb[iglobal_y,jglobal_x] + Mbe[2*ilocal+1,2*jlocal]
    
        if cls.robin:
            cls.Mb = cls.Mb
            cls.u_prime_fluid_x = np.zeros((cls.mesh.npoints), dtype='float')
            cls.u_prime_fluid_y = np.zeros((cls.mesh.npoints), dtype='float')
            cls.u_prime_fluid = np.zeros((2*cls.mesh.npoints), dtype='float')
            
            cls.u_prime_fluid_x[cls.mesh.IENbound] = cls.mesh.fluid.vx[cls.mesh.IENbound_orig]
            cls.u_prime_fluid_y[cls.mesh.IENbound] = cls.mesh.fluid.vy[cls.mesh.IENbound_orig]
            
            for i in range(cls.mesh.npoints):
                cls.u_prime_fluid[2*i] = cls.u_prime_fluid_x[i]
                cls.u_prime_fluid[2*i+1] = cls.u_prime_fluid_y[i]
            
            
        else:
        #Calculates force vector
            for bound in cls.BC:
                for i in range(len(cls.mesh.bound_dict[bound])):
                    if np.array(cls.BC[bound][2] != 'None').any():
                        if type(cls.BC[bound][2]) == np.ndarray:
                            cls.forces[2*cls.mesh.bound_dict[bound][i]] = cls.BC[bound][2][i]
                        else:
                            cls.forces[2*cls.mesh.bound_dict[bound][i]] = cls.BC[bound][2]
                    if np.array(cls.BC[bound][3]!= 'None').any():
                        if type(cls.BC[bound][2]) == np.ndarray:
                            cls.forces[2*cls.mesh.bound_dict[bound][i]+1] = cls.BC[bound][3][i]
                        else:
                            cls.forces[2*cls.mesh.bound_dict[bound][i]+1] = cls.BC[bound][3]
    @classmethod   
    def set_BCHE(cls, Res):
        
        cls.b = Res  
        
        #sets prescribed displacements
        for bound in cls.BC:
            for node in cls.mesh.bound_dict[bound]:
                if cls.BC[bound][0] != 'None':
                    row = cls.A.getrow(2*node)
                    for col in row.indices:
                        cls.A[2*node,col] = 0
                    cls.A[2*node,2*node] = 1.0
                    # cls.b[2*node] = cls.BC[bound][0]
                    cls.b[2*node] = 0
                if cls.BC[bound][1] != 'None':
                    row = cls.A.getrow(2*node+1)
                    for col in row.indices:
                        cls.A[2*node+1,col] = 0
                    cls.A[2*node+1,2*node+1] = 1.0
                    # cls.b[2*node+1] = cls.BC[bound][1]
                    cls.b[2*node+1] = 0
    @classmethod   
    def set_BC(cls):
        #Calculates force vector
        # for bound in cls.BC:
        #     for i in range(len(cls.mesh.bound_dict[bound])):
        #         if cls.BC[bound][2] != 'None':
        #             if type(cls.BC[bound][2]) == np.ndarray:
        #                 cls.forces[2*cls.mesh.bound_dict[bound][i]] = cls.BC[bound][2][i]
        #             else:
        #                 cls.forces[2*cls.mesh.bound_dict[bound][i]] = cls.BC[bound][2]
        #         if cls.BC[bound][3] != 'None':
        #             if type(cls.BC[bound][2]) == np.ndarray:
        #                 cls.forces[2*cls.mesh.bound_dict[bound][i]+1] = cls.BC[bound][3][i]
        #             else:
        #                 cls.forces[2*cls.mesh.bound_dict[bound][i]+1] = cls.BC[bound][3]

        if cls.robin:
            cls.b = cls.b + sp.sparse.csr_matrix.dot(cls.alpha*cls.h*cls.Mb.tocsr(),cls.u_prime_fluid) - sp.sparse.csr_matrix.dot(cls.alpha*cls.gamma/(cls.dt*cls.beta)*cls.h*cls.Mb.tocsr(),cls.u_minus) + sp.sparse.csr_matrix.dot(cls.alpha*(1.0-cls.gamma/cls.beta)*cls.h*cls.Mb.tocsr(),cls.u_prime_minus) + sp.sparse.csr_matrix.dot(cls.alpha*cls.dt*((1.0-cls.gamma)-(cls.gamma/cls.beta)*(0.5-cls.beta))*cls.h*cls.Mb.tocsr(),cls.u_doubleprime_minus)
        else:
            cls.b = cls.b + sp.sparse.csr_matrix.dot(cls.h*cls.Mb.tocsr(),cls.forces)

        #sets prescribed displacements
        for bound in cls.BC:
            for node in cls.mesh.bound_dict[bound]:
                if cls.BC[bound][0] != 'None':
                    row = cls.A.getrow(2*node)
                    for col in row.indices:
                        cls.A[2*node,col] = 0
                    cls.A[2*node,2*node] = 1.0
                    cls.b[2*node] = cls.BC[bound][0]
                if cls.BC[bound][1] != 'None':
                    row = cls.A.getrow(2*node+1)
                    for col in row.indices:
                        cls.A[2*node+1,col] = 0
                    cls.A[2*node+1,2*node+1] = 1.0
                    cls.b[2*node+1] = cls.BC[bound][1]
                    
                   
    @classmethod   
    def calc_stressHE(cls):
        
        duxdx = sp.sparse.linalg.spsolve(cls.Ms.tocsr(),sp.sparse.csr_matrix.dot(cls.Gxs.tocsr(),cls.ux))
        duxdy = sp.sparse.linalg.spsolve(cls.Ms.tocsr(),sp.sparse.csr_matrix.dot(cls.Gys.tocsr(),cls.ux))
        
        duydx = sp.sparse.linalg.spsolve(cls.Ms.tocsr(),sp.sparse.csr_matrix.dot(cls.Gxs.tocsr(),cls.uy))
        duydy = sp.sparse.linalg.spsolve(cls.Ms.tocsr(),sp.sparse.csr_matrix.dot(cls.Gys.tocsr(),cls.uy))
        cls.duxdx = duxdx
        
        cls.E_x = duxdx +(1.0/2.0)*(duxdx**2 + duydx**2)
        cls.E_y = duydy + (1.0/2.0)*(duxdy**2 + duydy**2)
        cls.E_xy = duxdy + duydx + duxdy*duxdx + duydx*duydy
        
        cls.E_ = np.array([cls.E_x,cls.E_y,cls.E_xy])
        cls.PK_stress = np.transpose(cls.D@cls.E_)
        
        cls.PK_stress_x = cls.PK_stress[:,0]
        cls.PK_stress_y = cls.PK_stress[:,1]
        cls.PK_stress_xy = cls.PK_stress[:,2]
        
        #builds stress in a single 1D array
        k=0
        for i in range(cls.mesh.npoints):
            cls.PK_stress_vect[k] = cls.PK_stress_x[i]
            cls.PK_stress_vect[k+1] = cls.PK_stress_y[i]
            cls.PK_stress_vect[k+2] = cls.PK_stress_xy[i]
            k+=3
        
        F11 = 1.0 + duxdx
        F12 = duxdy
        F21 = duydx
        F22 = 1.0 + duydy
        
        detF = F11*F22 - F21*F12
        
        cls.sigma_x = 1.0/detF*(F11**2*cls.PK_stress_x + 2*F11*F12*cls.PK_stress_xy + F12**2*cls.PK_stress_y)
        cls.sigma_y = 1.0/detF*(F21**2*cls.PK_stress_x + 2*F21*F22*cls.PK_stress_xy + F22**2*cls.PK_stress_y)
        cls.tau_xy = 1.0/detF*(F21*F11*cls.PK_stress_x + (F22*F11 + F12*F21)*cls.PK_stress_xy + F22*F12*cls.PK_stress_y)
        
        cls.sigma[:,0] = cls.sigma_x
        cls.sigma[:,1] = cls.sigma_y
        cls.sigma[:,2] = cls.tau_xy
        
                    
        cls.sigma_VM = np.power(np.power(cls.sigma_x,2) + np.power(cls.sigma_y,2) - np.multiply(cls.sigma_x, cls.sigma_y) + 3.0*np.power(cls.tau_xy,2),0.5)
    
    @classmethod   
    def calc_stress(cls):
        
        duxdx = sp.sparse.linalg.spsolve(cls.Ms.tocsr(),sp.sparse.csr_matrix.dot(cls.Gxs.tocsr(),cls.ux))
        duxdy = sp.sparse.linalg.spsolve(cls.Ms.tocsr(),sp.sparse.csr_matrix.dot(cls.Gys.tocsr(),cls.ux))
        
        duydx = sp.sparse.linalg.spsolve(cls.Ms.tocsr(),sp.sparse.csr_matrix.dot(cls.Gxs.tocsr(),cls.uy))
        duydy = sp.sparse.linalg.spsolve(cls.Ms.tocsr(),sp.sparse.csr_matrix.dot(cls.Gys.tocsr(),cls.uy))
               
        cls.eps_x = duxdx
        cls.eps_y = duydy
        cls.eps_xy = duxdy + duydx
        
        cls.eps = np.array([cls.eps_x,cls.eps_y,cls.eps_xy])
        cls.sigma = np.transpose(cls.D@cls.eps)
        
        cls.sigma_x = cls.sigma[:,0]
        cls.sigma_y = cls.sigma[:,1]
        cls.tau_xy = cls.sigma[:,2]
        
        cls.PK_stress_x = cls.sigma_x
        cls.PK_stress_y = cls.sigma_x
        cls.PK_stress_xy = cls.sigma_x
                            
        cls.sigma_VM = np.power(np.power(cls.sigma_x,2) + np.power(cls.sigma_y,2) - np.multiply(cls.sigma_x, cls.sigma_y) + 3.0*np.power(cls.tau_xy,2),0.5)
      
    @classmethod 
    def calc_freq(cls, n_freq=10):
        for bound in cls.BC:
            for node in cls.mesh.bound_dict[bound]:
                if cls.BC[bound][0] != 'None':
                    cls.dof.remove(2*node)
                if cls.BC[bound][1] != 'None':
                    cls.dof.remove(2*node + 1)
                    
        cls.M_freq = lil_matrix( (len(cls.dof),len(cls.dof)),dtype='float' )
        cls.K_freq = lil_matrix( (len(cls.dof),len(cls.dof)),dtype='float' )
        for i in range(len(cls.dof)):
            for j in range(len(cls.dof)):
                cls.M_freq[i,j] = cls.M[cls.dof[i],cls.dof[j]]
                cls.K_freq[i,j] = cls.K[cls.dof[i],cls.dof[j]]
                
        # omega, modes = scipy.sparse.linalg.eigs(scipy.sparse.linalg.inv(cls.rho*cls.h*cls.M_freq.tocsc())*cls.h*cls.K_freq.tocsc(),6,None,None,'SM')
        # omega, modes = np.linalg.eig((scipy.sparse.linalg.inv(cls.rho*cls.h*cls.M_freq.tocsc())*cls.h*cls.K_freq.tocsc()).toarray())        
        #omega, modes = scipy.sparse.linalg.eigs(cls.h*cls.K_freq.tocsc(),6,cls.rho*cls.h*cls.M_freq.tocsc(),None,'SM')

        
        omega, modes = scipy.sparse.linalg.eigsh(
            cls.h * cls.K_freq.tocsc(),
            k=n_freq,
            M=cls.rho * cls.h * cls.M_freq.tocsc(),
            sigma=0.0,
            which='LM'
        )
        
        indexes_omega = np.argsort(omega)
        
        cls.omega_sort = omega[indexes_omega]
        modes = modes[:, indexes_omega]   
        # indexes_omega = np.argsort(omega)
        # cls.omega_sort = omega[indexes_omega]
        
        # print('---------------------Natural Frequencies--------------------------------')
        # print(cls.omega_sort)
        # print('------------------------------------------------------------------------')
        
        cls.u_w = np.zeros((2*cls.mesh.npoints,len(indexes_omega)), dtype = 'float')
        cls.u1 = modes[:,indexes_omega]
        cls.u_w[cls.dof,:] = 10*cls.u1

        
    @classmethod 
    def calc_dof(cls):
        cls.dof = []
        for i in range(cls.mesh.npoints):
            cls.dof.append(2*i)
            cls.dof.append(2*i + 1)
    
    @classmethod 
    def calc_init_accel(cls, HE = False):
        if HE:
            # cls.u_doubleprime = sp.sparse.linalg.spsolve(cls.rho*cls.h*cls.M.tocsr(),sp.sparse.csr_matrix.dot(cls.h*cls.Mb.tocsr(),cls.forces) - cls.Res_stress)
            # cls.u_doubleprime = np.zeros((2*cls.mesh.npoints), dtype='float')
            
            A = cls.rho*cls.h*cls.M.tocsr()
            b = sp.sparse.csr_matrix.dot(cls.h*cls.Mb.tocsr(),cls.forces) - cls.Res_stress
            
        else:
            # cls.u_doubleprime = sp.sparse.linalg.spsolve(cls.rho*cls.h*cls.M.tocsr(),sp.sparse.csr_matrix.dot(cls.h*cls.Mb.tocsr(),cls.forces) - sp.sparse.csr_matrix.dot(cls.h*cls.K.tocsr(),cls.u))
            # cls.u_doubleprime = np.zeros((2*cls.mesh.npoints), dtype='float')       
            A = cls.rho*cls.h*cls.M.tocsr()
            b = sp.sparse.csr_matrix.dot(cls.h*cls.Mb.tocsr(),cls.forces) - sp.sparse.csr_matrix.dot(cls.h*cls.K.tocsr(),cls.u)
            
        #sets prescribed displacements
        for bound in cls.BC:
            for node in cls.mesh.bound_dict[bound]:
                if cls.BC[bound][0] != 'None':
                    row = A.getrow(2*node)
                    for col in row.indices:
                        A[2*node,col] = 0
                    A[2*node,2*node] = 1.0
                    b[2*node] = cls.BC[bound][0]
                if cls.BC[bound][1] != 'None':
                    row = A.getrow(2*node+1)
                    for col in row.indices:
                        A[2*node+1,col] = 0
                    A[2*node+1,2*node+1] = 1.0
                    b[2*node+1] = cls.BC[bound][1]
        
        cls.u_doubleprime = sp.sparse.linalg.spsolve(A,b)
        
    @classmethod   
    def solve(cls,i, mesh_factor=0, refconfig_force = False, n=0):
        
        if cls.int_i == 0:          
            cls.build_quad_GQ()
            # cls.calc_bound_force()
            # cls.calc_init_accel()
        cls.int_i += 1  
        
        if n==0:
            cls.u_minus = cls.u.copy()
            cls.ux_minus = np.array([cls.u_minus[2*n] for n in range(cls.mesh.npoints)])
            cls.uy_minus = np.array([cls.u_minus[2*n+1] for n in range(cls.mesh.npoints)])
            cls.u_prime_minus = cls.u_prime.copy()
            cls.u_doubleprime_minus = cls.u_doubleprime.copy()
            
        cls.build_blocks()
        cls.calc_bound_force(refconfig_force) 
        cls.set_BC()
        
        # print (cls.b)
        if sys.platform == "win32":
            cls.u = sp.sparse.linalg.spsolve(cls.A.tocsr(),cls.b)
        
        else:
            #PETSC ----------------------------------------------------------------
            A = cls.A.copy()
            b = cls.b.copy()
            
            A_coo = A.tocoo()
            nsize = A.shape[0]
            
            A_coo = A_coo + sp.sparse.diags([1e-10 * (A_coo.diagonal() == 0)], [0])
            A_csr = A_coo.tocsr()  
            A_petsc = PETSc.Mat().createAIJ(size=A_csr.shape,
                                 csr=(A_csr.indptr, A_csr.indices, A_csr.data),
                                 comm=PETSc.COMM_SELF)
            
            # --- convert rhs vector b and solution vector x to PETSc Vec ---
            b_petsc = PETSc.Vec().createWithArray(b, comm=PETSc.COMM_SELF)
            x_petsc = PETSc.Vec().createSeq(nsize)
            
            # --- setup solver (preonly) ---
            ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
            ksp.setOperators(A_petsc)

            # direct solver
            ksp.setType('preonly')         # solver type
            ksp.getPC().setType('lu')      # direct solver
            #ksp.getPC().setFactorSolverType('superlu') # multithread
            #ksp.getPC().setFactorSolverType('umfpack') # serial 
            ksp.getPC().setFactorSolverType('umfpack')
            
            ksp.setFromOptions()
            ksp.solve(b_petsc, x_petsc)
            
            cls.u = x_petsc.getArray()
        
        # print(sp.sparse.csr_matrix.sum(cls.A))
        # print(np.sum(cls.b))
        
        #-----------teste não Newmark------------------------------------------
        
        # cls.u_prime_minus = cls.u_prime.copy()
        # cls.u_prime = (cls.u - cls.u_minus)/cls.dt
        
        # cls.u_doubleprime_minus = cls.u_doubleprime.copy()
        # cls.u_doubleprime = (cls.u_prime - cls.u_prime_minus)/cls.dt
        #-----------------------------------------------------------------------
        
        cls.u_doubleprime = (cls.u - cls.u_minus - cls.dt*cls.u_prime_minus - (cls.dt**2)*(0.5-cls.beta)*cls.u_doubleprime_minus)/(cls.beta*cls.dt**2)
        
        cls.u_prime = cls.u_prime_minus + cls.dt*((1.0-cls.gamma)*cls.u_doubleprime_minus + cls.gamma*cls.u_doubleprime)
        
       
        cls.ux = np.array([cls.u[2*n] for n in range(cls.mesh.npoints)])
        cls.uy = np.array([cls.u[2*n+1] for n in range(cls.mesh.npoints)])
        
        
        if not cls.mesh.FSI_flag:
            cls.mesh.X = cls.X_orig + cls.ux
            cls.mesh.Y = cls.Y_orig + cls.uy
        
        cls.calc_stress()
        
        if cls.mesh.FSI_flag:
            if cls.relax:
                w_relax_min = 0.01
                w_relax_max = 0.9
                if n == 0:
                    cls.w_relax = 0.6
                    cls.r = cls.u - cls.u_relax
                else:
                    r_ant = cls.r.copy()
                    cls.r = cls.u - cls.u_relax
                    delta_r = cls.r - r_ant
                    cls.w_relax = -cls.w_relax*(np.dot(r_ant,delta_r))/np.dot(delta_r,delta_r)
                    cls.w_relax = max(w_relax_min,min(cls.w_relax,w_relax_max))
            else:
                cls.w_relax = 1.0
                
            
            cls.u_relax = (1-cls.w_relax)*cls.u_relax + cls.w_relax*cls.u
            cls.ux_relax = np.array([cls.u_relax[2*n] for n in range(cls.mesh.npoints)])
            cls.uy_relax = np.array([cls.u_relax[2*n+1] for n in range(cls.mesh.npoints)])
            
            accel = (cls.u_relax - cls.u_minus - cls.dt*cls.u_prime_minus - (cls.dt**2)*(0.5-cls.beta)*cls.u_doubleprime_minus)/(cls.beta*cls.dt**2)
            cls.u_prime_relax = cls.u_prime_minus + cls.dt*((1.0-cls.gamma)*cls.u_doubleprime_minus + cls.gamma*accel) #(1-alpha)*u_prime_relax_ant + alpha*cls.u_prime 
            cls.vx_relax = np.array([cls.u_prime_relax[2*n] for n in range(cls.mesh.npoints)])
            cls.vy_relax = np.array([cls.u_prime_relax[2*n+1] for n in range(cls.mesh.npoints)])
                     
            if not cls.robin:
                cls.mesh.fluid.vx[cls.mesh.IEN_orig] = cls.vx_relax[cls.mesh.IEN] #cls.u_prime_x[cls.mesh.IEN]
                cls.mesh.fluid.vy[cls.mesh.IEN_orig] = cls.vy_relax[cls.mesh.IEN] #cls.u_prime_y[cls.mesh.IEN]
                cls.mesh.fluid.p_relax = (1-cls.w_relax)*cls.mesh.fluid.p_relax + cls.w_relax*cls.mesh.fluid.p
            
            cls.mesh.X = cls.X_orig + cls.ux
            cls.mesh.Y = cls.Y_orig + cls.uy
            # cls.mesh.fluidmesh.mesh_velocity[cls.mesh.IEN_orig,0] = cls.u_prime_x[cls.mesh.IEN]#cls.vx_relax[cls.mesh.IEN] #cls.u_prime_x[cls.mesh.IEN]
            # cls.mesh.fluidmesh.mesh_velocity[cls.mesh.IEN_orig,1] = cls.u_prime_y[cls.mesh.IEN]#cls.vy_relax[cls.mesh.IEN] #cls.u_prime_y[cls.mesh.IEN]
            # cls.mesh.fluidmesh.mesh_displacement[cls.mesh.IEN_orig,0] = cls.u_prime_x[cls.mesh.IEN]*cls.dt#cls.vx_relax[cls.mesh.IEN]*cls.dt #cls.u_prime_x[cls.mesh.IEN]*cls.dt
            # cls.mesh.fluidmesh.mesh_displacement[cls.mesh.IEN_orig,1] = cls.u_prime_y[cls.mesh.IEN]*cls.dt#cls.vy_relax[cls.mesh.IEN]*cls.dt #cls.u_prime_y[cls.mesh.IEN]*cls.dt

            # cls.mesh.fluidmesh.X[cls.mesh.IEN_orig] = cls.X_orig[cls.mesh.IEN] + cls.ux_relax[cls.mesh.IEN] #cls.mesh.X[cls.mesh.IEN]
            # cls.mesh.fluidmesh.Y[cls.mesh.IEN_orig] = cls.Y_orig[cls.mesh.IEN] + cls.uy_relax[cls.mesh.IEN] #cls.mesh.Y[cls.mesh.IEN]
            
        
        return cls.u, cls.u_w
                    
                    
    @classmethod   
    def solve_HE(cls, i, mesh_factor=0, refconfig_force = False, n=0):
        
        # if i == 0:          
        #     cls.build_quad_GQHE()
        #     cls.calc_bound_force()
        #     cls.calc_init_accel(True)
        if cls.int_i == 0:          
            cls.build_quad_GQ()

        cls.int_i += 1 
                    
        tol = 1e-8
        error = 1.0

        du = np.zeros((2*cls.mesh.npoints), dtype='float')
        if n==0:
            cls.u_minus = cls.u.copy()
            cls.ux_minus = np.array([cls.u_minus[2*n] for n in range(cls.mesh.npoints)])
            cls.uy_minus = np.array([cls.u_minus[2*n+1] for n in range(cls.mesh.npoints)])
            cls.u_doubleprime_minus = cls.u_doubleprime.copy()
            cls.u_prime_minus = cls.u_prime.copy()
        
        k = 1
        while error > tol and k<=30:
  
            cls.u = cls.u + du
            
            cls.u_doubleprime = (cls.u - cls.u_minus - cls.dt*cls.u_prime_minus - (cls.dt**2)*(0.5-cls.beta)*cls.u_doubleprime_minus)/(cls.beta*cls.dt**2)       
            cls.u_prime = cls.u_prime_minus + cls.dt*((1.0-cls.gamma)*cls.u_doubleprime_minus + cls.gamma*cls.u_doubleprime)
            
            cls.ux = np.array([cls.u[2*n] for n in range(cls.mesh.npoints)])
            cls.uy = np.array([cls.u[2*n+1] for n in range(cls.mesh.npoints)])
                        
            cls.build_quad_GQHE()
            cls.build_blocks(True)
            cls.calc_bound_force(refconfig_force)
            
            Res = sp.sparse.csr_matrix.dot(cls.h*cls.Mb.tocsr(),cls.forces) + sp.sparse.csr_matrix.dot(cls.rho*cls.h*cls.M.tocsr(), (1.0/cls.Fr**2)*cls.g) - cls.h*cls.Res_stress - sp.sparse.csr_matrix.dot(cls.rho*cls.h*cls.M.tocsr(),cls.u_doubleprime)     
            cls.set_BCHE(Res)
            
            if sys.platform == "win32":
                du = sp.sparse.linalg.spsolve(cls.A.tocsr(),cls.b)
            
            else:
                #PETSC ----------------------------------------------------------------
                A = cls.A.copy()
                b = cls.b.copy()
                
                A_coo = A.tocoo()
                nsize = A.shape[0]
                
                A_coo = A_coo + sp.sparse.diags([1e-10 * (A_coo.diagonal() == 0)], [0])
                A_csr = A_coo.tocsr()  
                A_petsc = PETSc.Mat().createAIJ(size=A_csr.shape,
                                     csr=(A_csr.indptr, A_csr.indices, A_csr.data),
                                     comm=PETSc.COMM_SELF)
                
                # --- convert rhs vector b and solution vector x to PETSc Vec ---
                b_petsc = PETSc.Vec().createWithArray(b, comm=PETSc.COMM_SELF)
                x_petsc = PETSc.Vec().createSeq(nsize)
                
                # --- setup solver (preonly) ---
                ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                ksp.setOperators(A_petsc)

                # direct solver
                ksp.setType('preonly')         # solver type
                ksp.getPC().setType('lu')      # direct solver
                #ksp.getPC().setFactorSolverType('superlu') # multithread
                #ksp.getPC().setFactorSolverType('umfpack') # serial 
                ksp.getPC().setFactorSolverType('umfpack')
                
                ksp.setFromOptions()
                ksp.solve(b_petsc, x_petsc)
                
                du = x_petsc.getArray()
            
            cls.calc_stressHE()
            
            error = np.sqrt(sum((Res)**2))
            Res_mod = np.sqrt(sum((Res)**2))
            
            print ('Iteration ' + str(k) + '-----Error = ' + str(error) + '---------Res = ' + str(Res_mod) + '-------max du = ' + str(max(abs(du))))
            k+=1
              
        
        if not cls.mesh.FSI_flag:
            cls.mesh.X = cls.X_orig + cls.ux
            cls.mesh.Y = cls.Y_orig + cls.uy
        
        if cls.mesh.FSI_flag:
            if cls.relax:
                w_relax_min = 0.01
                w_relax_max = 0.9
                if n == 0:
                    cls.w_relax = 0.6
                    cls.r = cls.u - cls.u_relax
                else:
                    r_ant = cls.r.copy()
                    cls.r = cls.u - cls.u_relax
                    delta_r = cls.r - r_ant
                    cls.w_relax = -cls.w_relax*(np.dot(r_ant,delta_r))/np.dot(delta_r,delta_r)
                    cls.w_relax = max(w_relax_min,min(cls.w_relax,w_relax_max))
            else:
                cls.w_relax = 1.0
                
            
            cls.u_relax = (1-cls.w_relax)*cls.u_relax + cls.w_relax*cls.u
            cls.ux_relax = np.array([cls.u_relax[2*n] for n in range(cls.mesh.npoints)])
            cls.uy_relax = np.array([cls.u_relax[2*n+1] for n in range(cls.mesh.npoints)])
            
            accel = (cls.u_relax - cls.u_minus - cls.dt*cls.u_prime_minus - (cls.dt**2)*(0.5-cls.beta)*cls.u_doubleprime_minus)/(cls.beta*cls.dt**2)
            cls.u_prime_relax = cls.u_prime_minus + cls.dt*((1.0-cls.gamma)*cls.u_doubleprime_minus + cls.gamma*accel) #(1-alpha)*u_prime_relax_ant + alpha*cls.u_prime 
            cls.vx_relax = np.array([cls.u_prime_relax[2*n] for n in range(cls.mesh.npoints)])
            cls.vy_relax = np.array([cls.u_prime_relax[2*n+1] for n in range(cls.mesh.npoints)])
                     
            if not cls.robin:
                cls.mesh.fluid.vx[cls.mesh.IEN_orig] = cls.vx_relax[cls.mesh.IEN] #cls.u_prime_x[cls.mesh.IEN]
                cls.mesh.fluid.vy[cls.mesh.IEN_orig] = cls.vy_relax[cls.mesh.IEN] #cls.u_prime_y[cls.mesh.IEN]
                cls.mesh.fluid.p_relax = (1-cls.w_relax)*cls.mesh.fluid.p_relax + cls.w_relax*cls.mesh.fluid.p
            

            cls.mesh.X = cls.X_orig + cls.ux
            cls.mesh.Y = cls.Y_orig + cls.uy
            # cls.mesh.fluidmesh.mesh_velocity[cls.mesh.IEN_orig,0] = cls.u_prime_x[cls.mesh.IEN]#cls.vx_relax[cls.mesh.IEN] #cls.u_prime_x[cls.mesh.IEN]
            # cls.mesh.fluidmesh.mesh_velocity[cls.mesh.IEN_orig,1] = cls.u_prime_y[cls.mesh.IEN]#cls.vy_relax[cls.mesh.IEN] #cls.u_prime_y[cls.mesh.IEN]
            # cls.mesh.fluidmesh.mesh_displacement[cls.mesh.IEN_orig,0] = cls.u_prime_x[cls.mesh.IEN]*cls.dt#cls.vx_relax[cls.mesh.IEN]*cls.dt #cls.u_prime_x[cls.mesh.IEN]*cls.dt
            # cls.mesh.fluidmesh.mesh_displacement[cls.mesh.IEN_orig,1] = cls.u_prime_y[cls.mesh.IEN]*cls.dt#cls.vy_relax[cls.mesh.IEN]*cls.dt #cls.u_prime_y[cls.mesh.IEN]*cls.dt

            # cls.mesh.fluidmesh.X[cls.mesh.IEN_orig] = cls.X_orig[cls.mesh.IEN] + cls.ux_relax[cls.mesh.IEN] #cls.mesh.X[cls.mesh.IEN]
            # cls.mesh.fluidmesh.Y[cls.mesh.IEN_orig] = cls.Y_orig[cls.mesh.IEN] + cls.uy_relax[cls.mesh.IEN] #cls.mesh.Y[cls.mesh.IEN]
                    
                  
        return cls.u
    
    @classmethod 
    def update_fluidmesh(cls,mesh_factor=0, n=0):
        if cls.mesh.FSI_flag:
            # cls.mesh.fluidmesh.mesh_velocity[cls.mesh.IEN_orig,0] = cls.u_prime_x[cls.mesh.IEN]
            # cls.mesh.fluidmesh.mesh_velocity[cls.mesh.IEN_orig,1] = cls.u_prime_y[cls.mesh.IEN]
            
            # cls.mesh.fluidmesh.mesh_displacement[cls.mesh.IEN_orig,0] = cls.u_prime_x[cls.mesh.IEN]*cls.dt
            # cls.mesh.fluidmesh.mesh_displacement[cls.mesh.IEN_orig,1] = cls.u_prime_y[cls.mesh.IEN]*cls.dt
            
            # cls.mesh.fluidmesh.X[cls.mesh.IEN_orig] = cls.mesh.X[cls.mesh.IEN]
            # cls.mesh.fluidmesh.Y[cls.mesh.IEN_orig] = cls.mesh.Y[cls.mesh.IEN]
            
            # # Code for exponential mesh movement            
            # for node in cls.mesh.fluidmesh.node_list:
            #     if node.ID not in cls.mesh.IEN_orig and node.ID not in cls.mesh.fluidmesh.IENbound:
            #         factor = -mesh_factor*node.FSI_dist[1]
            #         cls.mesh.fluidmesh.mesh_velocity[node.ID,0] = cls.mesh.fluidmesh.mesh_velocity[node.FSI_dist[0],0]*np.exp(factor)
            #         cls.mesh.fluidmesh.mesh_velocity[node.ID,1] = cls.mesh.fluidmesh.mesh_velocity[node.FSI_dist[0],1]*np.exp(factor)
            #         cls.mesh.fluidmesh.mesh_displacement[node.ID,0] = cls.mesh.fluidmesh.mesh_velocity[node.ID,0]*cls.dt
            #         cls.mesh.fluidmesh.mesh_displacement[node.ID,1] = cls.mesh.fluidmesh.mesh_velocity[node.ID,1]*cls.dt
            #         cls.mesh.fluidmesh.X[node.ID] += cls.mesh.fluidmesh.mesh_displacement[node.ID,0]
            #         cls.mesh.fluidmesh.Y[node.ID] += cls.mesh.fluidmesh.mesh_displacement[node.ID,1]
            
            # Determining matrix K for mesh solution
            vector_x = np.zeros((cls.mesh.fluidmesh.npoints), dtype = 'float')
            vector_y = np.zeros((cls.mesh.fluidmesh.npoints), dtype = 'float')
            for point in np.unique(cls.mesh.fluidmesh.IENbound):
                row = cls.mesh.fluidmesh.K.getrow(point)
                for col in row.indices:
                    cls.mesh.fluidmesh.K[point,col] = 0
                cls.mesh.fluidmesh.K[point,point] = 1.0
            for point in np.unique(cls.mesh.IEN_orig):
                row = cls.mesh.fluidmesh.K.getrow(point)
                for col in row.indices:
                    cls.mesh.fluidmesh.K[point,col] = 0
                cls.mesh.fluidmesh.K[point,point] = 1.0
            
            #Code for system solution for mesh displacement
            # vector_x[cls.mesh.IEN_orig] = cls.ux[cls.mesh.IEN] - cls.ux_minus[cls.mesh.IEN]
            # vector_y[cls.mesh.IEN_orig] = cls.uy[cls.mesh.IEN] - cls.uy_minus[cls.mesh.IEN]
            vector_x[cls.mesh.IEN_orig] = cls.ux_relax[cls.mesh.IEN] - cls.ux_minus[cls.mesh.IEN]
            vector_y[cls.mesh.IEN_orig] = cls.uy_relax[cls.mesh.IEN] - cls.uy_minus[cls.mesh.IEN]
            
            # mesh_displacement_ant = cls.mesh.fluidmesh.mesh_displacement.copy()
            if n == 0:
                # mesh_displacement_ant = np.zeros((cls.mesh.fluidmesh.npoints,2), dtype='float')
                cls.X_minus = cls.mesh.fluidmesh.X.copy()
                cls.Y_minus = cls.mesh.fluidmesh.Y.copy()
                
            cls.mesh.fluidmesh.mesh_displacement[:,0] = sp.sparse.linalg.spsolve(cls.mesh.fluidmesh.K,vector_x)
            cls.mesh.fluidmesh.mesh_displacement[:,1] = sp.sparse.linalg.spsolve(cls.mesh.fluidmesh.K,vector_y)
            
            cls.mesh.fluidmesh.mesh_velocity = cls.mesh.fluidmesh.mesh_displacement/cls.dt
            
            cls.mesh.fluidmesh.X = cls.X_minus + cls.mesh.fluidmesh.mesh_displacement[:,0]
            cls.mesh.fluidmesh.Y = cls.Y_minus + cls.mesh.fluidmesh.mesh_displacement[:,1]
            
            # cls.mesh.fluidmesh.X += (cls.mesh.fluidmesh.mesh_displacement[:,0] - mesh_displacement_ant[:,0])
            # cls.mesh.fluidmesh.Y += (cls.mesh.fluidmesh.mesh_displacement[:,1] - mesh_displacement_ant[:,1])
            
            # #Code for system solution for mesh velocity
            # vector_x[cls.mesh.IEN_orig] = cls.u_prime_x[cls.mesh.IEN]
            # vector_y[cls.mesh.IEN_orig] = cls.u_prime_y[cls.mesh.IEN]
            
            # cls.mesh.fluidmesh.mesh_velocity[:,0] = sp.sparse.linalg.spsolve(cls.mesh.fluidmesh.K,vector_x)
            # cls.mesh.fluidmesh.mesh_velocity[:,1] = sp.sparse.linalg.spsolve(cls.mesh.fluidmesh.K,vector_y)
            
            # cls.mesh.fluidmesh.mesh_displacement = cls.mesh.fluidmesh.mesh_velocity*cls.dt
            
            # cls.mesh.fluidmesh.X += cls.mesh.fluidmesh.mesh_displacement[:,0]
            # cls.mesh.fluidmesh.Y += cls.mesh.fluidmesh.mesh_displacement[:,1]
            # # Exact position calculated by the solid solver
            # cls.mesh.fluidmesh.X[cls.mesh.IEN_orig] = cls.mesh.X[cls.mesh.IEN]
            # cls.mesh.fluidmesh.Y[cls.mesh.IEN_orig] = cls.mesh.Y[cls.mesh.IEN]
                    
    
    @classmethod   
    def solve_static(cls, nat_freq, n_freq=10):
        cls.build_quad_GQ()
        cls.build_blocks_static()
        cls.calc_bound_force()
        cls.set_BC()
        
        if nat_freq:
            cls.calc_freq(n_freq)
        
        cls.u = sp.sparse.linalg.spsolve(cls.A.tocsr(),cls.b)
        
        cls.ux = np.array([cls.u[2*n] for n in range(cls.mesh.npoints)])
        cls.uy = np.array([cls.u[2*n+1] for n in range(cls.mesh.npoints)])
        
        cls.mesh.X = cls.X_orig + cls.ux
        cls.mesh.Y = cls.Y_orig + cls.uy
        
        cls.calc_stress()
        
        return cls.u, cls.u_w
    
    @classmethod   
    def solve_staticHE(cls):
        
        tol = 0.000001
        error = 1.0

        du = np.zeros((2*cls.mesh.npoints), dtype='float')
        
        cls.u, uw = FEM.solve_static(False)
        i = 1
        while error > tol and i<=30:
  
            cls.u = cls.u + du
            
            cls.ux = np.array([cls.u[2*n] for n in range(cls.mesh.npoints)])
            cls.uy = np.array([cls.u[2*n+1] for n in range(cls.mesh.npoints)])
                        
            cls.build_quad_GQHE()
            cls.build_blocks_static(True)
            cls.calc_bound_force()
            
            Res = sp.sparse.csr_matrix.dot(cls.h*cls.Mb.tocsr(),cls.forces) + sp.sparse.csr_matrix.dot(cls.rho*cls.h*cls.M.tocsr(), (1.0/cls.Fr**2)*cls.g) - cls.h*cls.Res_stress          
            cls.set_BCHE(Res)
            
            du = sp.sparse.linalg.spsolve(cls.A.tocsr(),cls.b)
            
            cls.calc_stressHE()
            
            error = np.sqrt(sum((Res)**2))
            Res_mod = np.sqrt(sum((Res)**2))
            
            print ('Iteration ' + str(i) + '-----Error = ' + str(error) + '---------Res = ' + str(Res_mod))
            i+=1
            
        cls.mesh.X = cls.X_orig + cls.ux
        cls.mesh.Y = cls.Y_orig + cls.uy
            
            
        
        return cls.u
        
        
        