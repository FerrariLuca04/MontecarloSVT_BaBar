import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.optimize import curve_fit
import scipy.optimize as opt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec
import sys

with open('BaBar_parameters.txt') as f:
    lines = f.readlines()[2:]

N_tot = None
eE = None
pE = None
n_l = None
R = []
d = []
X0 = []
sigmaZ = []
sigmaPhi = []

for i, line in enumerate(lines):
    values = line.strip().split()

    if i == 0:
        N_tot = float(values[0])
        eE = float(values[1])
        pE = float(values[2])
        n_l = int(values[3])
        R.append(float(values[4]))
        d.append(float(values[5]))
        X0.append(float(values[6]))
        sigmaZ.append(float(values[7]))
        sigmaPhi.append(float(values[8]))

    else:
        offset = 4
        for j, val in enumerate(values):
            idx = j + offset
            v = float(val)
            if idx == 4:
                R.append(v)
            elif idx == 5:
                d.append(v)
            elif idx == 6:
                X0.append(v)
            elif idx == 7:
                sigmaZ.append(v)
            elif idx == 8:
                sigmaPhi.append(v)


# Debug sets
debug = False
MSC = True
Save = True

# Valori costanti

c = 300 #[um/ps]................velocità della luce

Me = 0.51099e-3 #[GeV]...........massa dell'esettrone
MY = 10.5794 #[GeV]..............massa di Y(4S)
MB = 5.27972 #[GeV]..............massa di B
MD0 = 1.86484 #[GeV].............massa si D0
MD = 2.01026 #[GeV]..............massa di D*
Mpi = 139.57039e-3 #[GeV]........massa di pi carico

deltaM = 0.5069 # [h_r/ps].......differenza di massa tra gli autostati di H
tauB = 1.517 #[ps]...............vita media di B

EY = eE + pE 
PY = np.sqrt(EY**2 - MY**2)
Qimpulse_Y = np.array([
    EY,
    PY,
    0,
    0
]) #.............................energia ed impulso diY(4S)

betaY = np.array([PY/EY,0,0])
betagamma = PY/MY


# MATRICE DI LORENTZ........................................................................................
def LMatrix(beta):
    gamma = 1/np.sqrt(1-np.dot(beta,beta))
    out_b = np.outer(beta,beta)
    I = np.eye(3)

    spazial = I + (gamma - 1) * out_b/np.dot(beta,beta)
    L = np.zeros((4,4))
    L[0,0] = gamma
    L[0,1:] = -gamma * beta
    L[1:,0] = -gamma * beta
    L[1:,1:] = spazial
    return L
Lorentz_Y = LMatrix(-betaY)
# FUNZIONE DI ASIMMETRIA CP..........................................................................................
S = -0.66
C = -0.3
def PDF(x,q):
     exp = np.exp(-abs(x)/(tauB))
     tri = -q*C*np.cos(deltaM*x)+q*S*np.sin(deltaM*x)
     return 1/(4*tauB)*exp*(1+tri)
def PDF_random(q):
    PDF_max = PDF(0,q)
    while True:
        deltaT = np.random.uniform(-10*tauB,10*tauB)
        p = np.random.uniform(0,PDF_max)
        PDF_value = PDF(deltaT,q)
        if p<=PDF_value:
            break 
    return deltaT

# DISTRIBUZIONE UNIFORME SULLA SFERA............................................................................................
def uniform_sphere():
    phi = np.random.uniform(0, 2*np.pi)
    costheta = np.random.uniform(-1, 1)
    sintheta = np.sqrt(1 - costheta**2)
    return np.array([
        sintheta * np.cos(phi),
        sintheta * np.sin(phi),
        costheta
    ])

# RICOSTRUZIONE DELLE HITS............................................................................................
def hit(x0, v, r):
    y0, z0 = x0[1], x0[2]
    vy, vz = v[1], v[2]

    A = vy**2 + vz**2
    B = 2 * (y0 * vy + z0 * vz)
    C = y0**2 + z0**2 - r**2

    if A <= 0:
        return None

    discriminant = B**2 - 4*A*C
    if discriminant < 0:
        return None

    sqrt_disc = np.sqrt(discriminant)
    t1, t2 = sorted([(-B - sqrt_disc) / (2*A), (-B + sqrt_disc) / (2*A)])

    for t in [t1, t2]:
        if t > 0:
            return x0 + t * v
    return None

# FUNZIONE CHE GENERA GLI ERRORI STATISTICI............................................................................................
def statErr(pos, sigmaz, sigmaphi, r):
    pos = np.array(pos)
    
    r_vec = np.array([0, pos[1], pos[2]])
    r_norm = np.linalg.norm(r_vec)

    x_hat = np.array([1,0,0])
    r_hat = r_vec / r_norm
    phi_hat = np.array([0, -r_hat[2], r_hat[1]])

    dx = np.random.uniform(-sigmaz/2, sigmaz/2)
    dphi = np.random.uniform(-sigmaphi/2, sigmaphi/2)
    
    displacement = dx * x_hat + dphi * phi_hat

    return pos + displacement

def msc(thick, X0, vector, Qimpulse):
    P_msc = np.linalg.norm(Qimpulse[1:])
    beta = P_msc/Qimpulse[0]
    

    phi0 = 13.6e-3/(beta*P_msc) * np.sqrt(thick/(X0*1e4)) * (1 + 0.038*np.log(thick/(X0*1e4)))
    phi_ms = np.random.normal(0,phi0)
    
    v = uniform_sphere()
    w = np.cross(vector,v)
    return phi_ms, vector*np.cos(phi_ms) + w*np.sin(phi_ms)


# RICOSTRUZIONE DEI VERTICI............................................................................................
import numpy as np

def fit_line(points):
    points = np.array(points)
    center = np.mean(points, axis=0)
    centered = points - center
    _, _, Vt = np.linalg.svd(centered)
    direction = Vt[0]
    direction = direction/np.linalg.norm(direction)
    return center, direction

def intersection(p1, d1, p2, d2):
    w0 = p1 - p2
    a = np.dot(d1, d1)
    b = np.dot(d1, d2)
    c = np.dot(d2, d2)
    d = np.dot(d1, w0)
    e = np.dot(d2, w0)
    
    denom = a*c - b*b
    if denom == 0:
        t = 0
        s = e / c if c != 0 else 0
    else:
        t = (b*e - c*d) / denom
        s = (a*e - b*d) / denom

    point_on_L1 = p1 + t * d1
    point_on_L2 = p2 + s * d2
    midpoint = (point_on_L1 + point_on_L2) / 2
    return midpoint

def rec_vertex(points1, points2):
    center1, dir1 = fit_line(points1)
    center2, dir2 = fit_line(points2)
    vertex = intersection(center1, dir1, center2, dir2)
    return [center1, dir1], [center2, dir2], vertex

def dist(points,track):
    c = track[0]
    d = track[1]
    points = np.array(points)
    res = []
    for p in points:
        num = np.linalg.norm(np.cross(p-c,d))
        den = np.linalg.norm(d)
        
        res.append(num/den)
    return res

# FUNZIONI DI GENERAZIONE DI EVENTI....................................................................................

def B_Decay(q):
    dir = uniform_sphere()

    EB_cm = MY/2.
    PB_cm = np.sqrt(EB_cm**2 - MB**2)
    PB_cm_vector = PB_cm * dir
    Qimpulse_B_cm = np.array([
        EB_cm,
        *PB_cm_vector
    ])
    Qimpulse_Btag_cm = np.array([
        EB_cm,
        *-PB_cm_vector
    ])

    deltaT = PDF_random(q)
    if deltaT<0:
        t1 = np.random.exponential(tauB) - deltaT
    elif deltaT>=0:
        t1 = np.random.exponential(tauB)
    t2 = t1 + deltaT

    r1 = c * t1 * PB_cm/EB_cm
    r2 = c * t2 * PB_cm/EB_cm
    r1_vector = r1 * dir
    r2_vector = -r2 * dir
    Qvector_Btag_cm = np.array([
        c * t1,
        *r1_vector
    ])
    Qvector_B_cm = np.array([
        c * t2,
        *r2_vector
    ])
    
    return Qimpulse_B_cm, Qimpulse_Btag_cm, Qvector_B_cm, Qvector_Btag_cm, deltaT

def Pi_gen():
    dir = uniform_sphere()

    Epi_cm = MB/2

    Ppi_cm = np.sqrt(Epi_cm**2 - Mpi**2)
    Ppi_cm_vector = Ppi_cm*dir
    Qimpulse_pipos_cm = np.array([
        Epi_cm,
        *Ppi_cm_vector
    ])
    Qimpulse_pineg_cm = np.array([
        Epi_cm,
        *-Ppi_cm_vector
    ])
    return Qimpulse_pipos_cm, Qimpulse_pineg_cm

def Tag_gen():
    while True:
        ED_cm = np.random.uniform(MD,MB-Me)
        Ee_cm = np.random.uniform(Me,MB-MD)
        PD_cm = np.sqrt(ED_cm**2 - MD**2)
        Pe_cm = np.sqrt(Ee_cm**2 - Me**2)
        pD_cm = uniform_sphere()
        pe_cm = uniform_sphere()
        Pvector_D = PD_cm * pD_cm
        Pvector_e = Pe_cm * pe_cm

        Pvector_v = -Pvector_D - Pvector_e
        Ev_cm = np.linalg.norm(Pvector_v)

        if abs(MB - ED_cm - Ee_cm - Ev_cm)<1e-5:
            break
        
        Qimpulse_e_cm = np.array([
            Ee_cm,
            *Pvector_e
        ])

        dir2 = uniform_sphere()
        Epi_cm2 = (Mpi**2 - MD0**2 + MD**2)/(2*MD)
        Ppi_cm2 = np.sqrt(Epi_cm2**2 - Mpi**2)
        Ppi_cm2_vector = Ppi_cm2 * dir2
        Qimpulse_pi_cm2 = np.array([
            Epi_cm2,
            *Ppi_cm2_vector
        ])

        beta_D = Pvector_D/ED_cm
        Lorentz_D = LMatrix(-beta_D)
        Qimpulse_pi_cm = Lorentz_D @ Qimpulse_pi_cm2

        return Qimpulse_e_cm, Qimpulse_pi_cm
# WHILE-CYCLE....................................................................................................
N = 0
p = 0
n = 0

Vertex_B = []
Vertex_Bbar = []
Deltas_Bcp = []
Deltas_Btag = []
deltatB = []
deltatBbar = []

check0_1 = []
check0_2 = []
check1 = []
check2 = []
check3 = []
check4 = []


while N<N_tot:
    phi = []
    '''
    I) GENERARE TUTTI GLI EVENTI: IL PRIMO 
    DECADIMENTO IN DUE MESONI B, POI I DECADIMENTI DI QUESTI;
    IL RISULTATO SONO I VERTICI DEI DUE B E GLIL IMPULSI 
    DEI PRODOTTI
    '''

    q = np.random.choice([-1,1])    #....................................................genero casualmente il sapore di Btag
    Qimpulse_B_cm, Qimpulse_Btag_cm, Qvector_B_cm, Qvector_Btag_cm, deltaT = B_Decay(q)
    
    Qimpulse_B = Lorentz_Y @ Qimpulse_B_cm
    Qimpulse_Btag = Lorentz_Y @ Qimpulse_Btag_cm

    Qvector_B = Lorentz_Y @ Qvector_B_cm
    Qvector_Btag = Lorentz_Y @ Qvector_Btag_cm  #........................................genero il decadimento di Y(4S) e trasformo nel laboratorio

    beta_B = Qimpulse_B[1:]/Qimpulse_B[0]
    beta_Btag = Qimpulse_Btag[1:]/Qimpulse_Btag[0]

    Qimpulse_pipos_cm, Qimpulse_pineg_cm = Pi_gen()

    Qimpulse_pipos = LMatrix(-beta_B) @ Qimpulse_pipos_cm
    Qimpulse_pineg = LMatrix(-beta_B) @ Qimpulse_pineg_cm    #...........................genero il decadimento di Bcp in due pi e trasformo nel laboratorio

    Qimpulse_e_cm, Qimpulse_pi_cm = Tag_gen()

    Qimpulse_e = LMatrix(-beta_Btag) @ Qimpulse_e_cm
    Qimpulse_pi = LMatrix(-beta_Btag) @ Qimpulse_pi_cm   #...............................genero il decadimento del Btag e trasformo del laboratorio


    Btag = Qvector_Btag[1:]
    Bcp = Qvector_B[1:]
    Vectors = {'pipos':{'pos0':Bcp, '4impulse':Qimpulse_pipos, 'hits':[], 'mesure':[], 'track':[], 'color':'red', 'label':r'$\pi^+$'},
               'pineg':{'pos0':Bcp, '4impulse':Qimpulse_pineg, 'hits':[], 'mesure':[], 'track':[], 'color':'blue', 'label':r'$\pi^-$'},
               'pi':{'pos0':Btag, '4impulse':Qimpulse_pi, 'hits':[], 'mesure':[], 'track':[], 'color':'green', 'label':r'$\pi$'},
               'e':{'pos0':Btag, '4impulse':Qimpulse_e, 'hits':[], 'mesure':[], 'track':[], 'color':'magenta', 'label':r'$e$'}}

    for particle in Vectors:
        hits = Vectors[particle]['hits']
        mesure = Vectors[particle]['mesure']
        b0 = Vectors[particle]['pos0']
        Qimpulse = Vectors[particle]['4impulse']
        v = Qimpulse[1:]/np.linalg.norm(Qimpulse[1:])
        for l in range(0,len(R)):
            r = R[l]*1e4
            '''
            II) RICOSTRUIRE LE HITS DELLE PARTICELLE SUI SENSORI DEL SVT
            '''
            hits.append(hit(b0,v,r))
            mesure.append(statErr(hit(b0,v,r),sigmaZ[l],sigmaPhi[l],r))
            if MSC:
                b0 = hits[-1]
                phi_msc, v = msc(d[l],X0[l],v,Qimpulse)
                phi.append(phi_msc)
    
    Vectors['pipos']['track'],Vectors['pineg']['track'],M_Bcp = rec_vertex(Vectors['pipos']['mesure'], Vectors['pineg']['mesure'])
    Vectors['pi']['track'],Vectors['e']['track'],M_Btag = rec_vertex(Vectors['pi']['mesure'], Vectors['e']['mesure'])


    '''
    III) SALVATAGGIO
    '''
    if q==1:
        Vertex_B.append(M_Bcp-M_Btag)
        deltatB.append(deltaT)
        p +=1
    elif q==-1:
        deltatBbar.append(deltaT)
        Vertex_Bbar.append(M_Bcp-M_Btag)
        n += 1

    Deltas_Bcp.append(M_Bcp-Bcp)
    Deltas_Btag.append(M_Btag-Btag)

    if debug:
        Qimpulse_Y_rec = Qimpulse_B+Qimpulse_Btag
        check1.append(Qimpulse_Y_rec-Qimpulse_Y)

        Qimpulse_B_rec = Qimpulse_pipos + Qimpulse_pineg
        check2.append(Qimpulse_B_rec-Qimpulse_B)

        check0_1.append(Qvector_B[1])
        check0_2.append(Qvector_Btag[1])

        for particle in Vectors:
            check3.extend(dist(Vectors[particle]['mesure'],Vectors[particle]['track']))

        check4.extend(phi)
        




    N += 1
    percent = N/N_tot * 100
    bar_length = 100
    filled = int(bar_length * percent / 100)
    bar = '█' * filled + '-' * (bar_length - filled)

    # Stampa barra nella stessa riga
    print(f'\rProgress: |{bar}| {percent:6.2f}%', end='')
    
print("\nCompleted Data")

Vertex_B = np.array(Vertex_B)
Vertex_Bbar = np.array(Vertex_Bbar)
Deltas_Bcp = np.array(Deltas_Bcp)
Deltas_Btag = np.array(Deltas_Btag)

'''
PLOT PER IL DEBUG
'''

if debug:
    check0_1 = np.array(check0_1)
    check0_2 = np.array(check0_2)
    check1 = np.array(check1)
    check2 = np.array(check2)
    check3 = np.array(check3)
    check4 = np.array(check4)


    c0 = plt.figure()
    plt.suptitle("Check 0")
    plt.hist(check0_1,100)
    plt.hist(check0_2,100)
    print("Check 0: completed")

    c1, ax_c1 = plt.subplots(8,1)
    plt.suptitle("Check 1")
    for i in range(0,4):
        ax_c1[i*2+1].axis("off")
        ax_c1[i*2].hist(check1[:,i],100)
    print("Check 1: completed")
    
    c2, ax_c2 = plt.subplots(8,1)
    plt.suptitle("Check 2")
    for i in range(0,4):
        ax_c2[i*2+1].axis("off")
        ax_c2[i*2].hist(check2[:,i],100)
    print("Check 2: completed")

    c3 = plt.figure()
    plt.suptitle("Check 3")
    plt.hist(check3,1000,range=(0,3*np.std(check3)))
    print("Check 3: completed")

    if MSC:
        c4 = plt.figure()
        plt.suptitle("Check 4")
        plt.hist(check4,1000,range=(-1*np.std(check4),np.std(check4)))
        print("Check 4: completed")

'''
CREARE UNA FIGURA PER VISUALIZZARE LA 
PRECISIONE SUI VERTICI
'''
deltaz_cp = Deltas_Bcp[:,0]
deltaz_tag = Deltas_Btag[:,0]

deltaT_cp = Deltas_Bcp[:,1:]
deltaT_tag = Deltas_Btag[:,1:]

deltaz = deltaz_cp-deltaz_tag
deltaT = deltaT_cp-deltaT_tag

fig01 = plt.figure(figsize=(15,6.7))
gs0 = gridspec.GridSpec(2, 4,
                       figure=fig01,
                       width_ratios=[30, 100,30, 130],
                       height_ratios=[30, 100],
                       hspace=0,
                       wspace = 0)
ax_T = fig01.add_subplot(gs0[1,1])
ax_Th = fig01.add_subplot(gs0[0,1])
ax_Tv = fig01.add_subplot(gs0[1,0])
ax_z = fig01.add_subplot(gs0[:,3])

# AX_T
density = gaussian_kde(deltaT.T)(deltaT.T)
ax_T.scatter(deltaT[:,0], deltaT[:,1], c=density, cmap='plasma', edgecolor='none', s=10)

# AX_TV & AX_TH
bin_edges = np.linspace(-500,500, 501)
countx, binsx = np.histogram(deltaT[:,0], bins=bin_edges)
county, binsy = np.histogram(deltaT[:,1], bins=bin_edges)
binsx_center = binsx[:-1] + (binsx[1]-binsx[0])
binsy_center = binsy[:-1] + (binsy[1]-binsy[0])

def gauss(x,A,m,s):
    return A * np.exp(-(m-x)**2/(2*s**2))
popt_x, pcov_x = curve_fit(gauss, binsx_center,countx,p0=[1,0,100],nan_policy='omit')
popt_y, pcov_y = curve_fit(gauss, binsy_center,county,p0=[1,0,10],nan_policy='omit')

xx = np.linspace(min(binsx_center),max(binsx_center),1000)
yy = np.linspace(min(binsy_center),max(binsy_center),1000)
ax_Th.stairs(countx,binsx,orientation='vertical')
ax_Th.plot(xx,gauss(xx,*popt_x))
ax_Tv.plot(gauss(yy,*popt_y),yy)
ax_Tv.stairs(county,binsy,orientation='horizontal')
ax_Tv.invert_xaxis()

# AX_Z
countz, binsz = np.histogram(deltaz, bins=bin_edges)
binsz_center = binsz[:-1] + (binsz[1]-binsz[0])
popt_z, pcov_z = curve_fit(gauss, binsz_center,countz,p0=[1,0,100],nan_policy='omit')
zz = np.linspace(min(binsz_center),max(binsz_center),1000)
ax_z.stairs(countz,binsz)
ax_z.plot(zz,gauss(zz,*popt_z))

L = 5*max(popt_x[2],popt_y[2])
ax_T.set_xlim((-L,L))
ax_T.set_ylim((-L,L))
ax_Tv.set_ylim((-L,L))
ax_Th.set_xlim((-L,L))
ax_z.set_xlim((-5*popt_z[2],5*popt_z[2]))
ax_Tv.set_ylabel(r'$\Delta y$  $[\mu m]$',fontsize=16)
ax_T.set_xlabel(r'$\Delta x$  $[\mu m]$',fontsize=16)
ax_z.set_xlabel(r'$\Delta z$  $[\mu m]$',fontsize=16)

ax_Th.set_title(rf"""Piano trasversale""", fontsize=23)
ax_Th.text(0,max(gauss(xx,*popt_x))/2, rf"""$\sigma_x$ = {abs(popt_x[2]):.2f} $\mu m$""", ha='center', va='center', fontsize=20)
ax_Tv.text(0,max(gauss(yy,*popt_y))/2, rf"""$\sigma_y$ = {abs(popt_y[2]):.2f} $\mu m$""", ha='center', va='center', rotation=90, fontsize=20)
ax_z.set_title(rf"""Longitudinale""", fontsize=23)
ax_z.text(0,max(gauss(zz,*popt_z))/2, rf"""$\sigma_z$ = {abs(popt_z[2]):.2f} $\mu m$""", ha='center', va='center', fontsize=20)



axes = fig01.get_axes()
for ax in axes:
    ax.grid(True, linestyle='--')

print("Figure 0: completed")

# FIGURA DI BCP..............................................................................................................
fig0 = plt.figure(figsize=(15,6.7))
gs0 = gridspec.GridSpec(2, 4,
                       figure=fig0,
                       width_ratios=[30, 100,30, 130],
                       height_ratios=[30, 100],
                       hspace=0,
                       wspace = 0)
ax_T = fig0.add_subplot(gs0[1,1])
ax_Th = fig0.add_subplot(gs0[0,1])
ax_Tv = fig0.add_subplot(gs0[1,0])
ax_z = fig0.add_subplot(gs0[:,3])

# AX_T
density_cp = gaussian_kde(deltaT_cp.T)(deltaT_cp.T)
ax_T.scatter(deltaT_cp[:,0], deltaT_cp[:,1], c=density_cp, cmap='plasma', edgecolor='none', s=10)

# AX_TV & AX_TH
bin_edges = np.linspace(-500,500, 501)
countx, binsx = np.histogram(deltaT_cp[:,0], bins=bin_edges)
county, binsy = np.histogram(deltaT_cp[:,1], bins=bin_edges)
binsx_center = binsx[:-1] + (binsx[1]-binsx[0])
binsy_center = binsy[:-1] + (binsy[1]-binsy[0])

def gauss(x,A,m,s):
    return A * np.exp(-(m-x)**2/(2*s**2))
popt_x, pcov_x = curve_fit(gauss, binsx_center,countx,p0=[1,0,100],nan_policy='omit')
popt_y, pcov_y = curve_fit(gauss, binsy_center,county,p0=[1,0,10],nan_policy='omit')

xx = np.linspace(min(binsx_center),max(binsx_center),1000)
yy = np.linspace(min(binsy_center),max(binsy_center),1000)
ax_Th.stairs(countx,binsx,orientation='vertical')
ax_Th.plot(xx,gauss(xx,*popt_x))
ax_Tv.plot(gauss(yy,*popt_y),yy)
ax_Tv.stairs(county,binsy,orientation='horizontal')
ax_Tv.invert_xaxis()

# AX_Z
countz, binsz = np.histogram(deltaz_cp, bins=bin_edges)
binsz_center = binsz[:-1] + (binsz[1]-binsz[0])
popt_z, pcov_z = curve_fit(gauss, binsz_center,countz,p0=[1,0,100],nan_policy='omit')
zz = np.linspace(min(binsz_center),max(binsz_center),1000)
ax_z.stairs(countz,binsz)
ax_z.plot(zz,gauss(zz,*popt_z))

L = 5*max(popt_x[2],popt_y[2])
ax_T.set_xlim((-L,L))
ax_T.set_ylim((-L,L))
ax_Tv.set_ylim((-L,L))
ax_Th.set_xlim((-L,L))
ax_z.set_xlim((-5*popt_z[2],5*popt_z[2]))
ax_Tv.set_ylabel(r'$\Delta y$  $[\mu m]$',fontsize=16)
ax_T.set_xlabel(r'$\Delta x$  $[\mu m]$',fontsize=16)
ax_z.set_xlabel(r'$\Delta z$  $[\mu m]$',fontsize=16)

ax_Th.set_title(rf"""Piano trasversale""", fontsize=23)
ax_Th.text(0,max(gauss(xx,*popt_x))/2, rf"""$\sigma_x$ = {abs(popt_x[2]):.2f} $\mu m$""", ha='center', va='center', fontsize=20)
ax_Tv.text(max(gauss(yy,*popt_y))/2,0, rf"""$\sigma_y$ = {abs(popt_y[2]):.2f} $\mu m$""", ha='center', va='center', rotation=90, fontsize=20)
ax_z.set_title(rf"""Longitudinale""", fontsize=23)
ax_z.text(0,max(gauss(zz,*popt_z))/2, rf"""$\sigma_z$ = {abs(popt_z[2]):.2f} $\mu m$""", ha='center', va='center', fontsize=20)


axes = fig0.get_axes()
for ax in axes:
    ax.grid(True, linestyle='--')
    ax.tick_params(axis='x',labelsize=16)
    ax.tick_params(axis='y',labelsize=16)

print("Figure 0: completed")

# FIGURA DI BTAG................................................................................................................
fig1 = plt.figure(figsize=(15,6.7))
gs1 = gridspec.GridSpec(2, 4,
                       figure=fig1,
                       width_ratios=[30, 100,30, 130],
                       height_ratios=[30, 100],
                       hspace=0,
                       wspace = 0)
ax_T = fig1.add_subplot(gs1[1,1])
ax_Th = fig1.add_subplot(gs1[0,1])
ax_Tv = fig1.add_subplot(gs1[1,0])
ax_z = fig1.add_subplot(gs1[:,3])

# AX_T
density_tag = gaussian_kde(deltaT_tag.T)(deltaT_tag.T)
ax_T.scatter(deltaT_tag[:,0], deltaT_tag[:,1], c=density_tag, cmap='plasma', edgecolor='none', s=10)

# AX_TV & AX_TH
bin_edges = np.linspace(-500,500, 501)
countx, binsx = np.histogram(deltaT_tag[:,0], bins=bin_edges)
county, binsy = np.histogram(deltaT_tag[:,1], bins=bin_edges)
binsx_center = binsx[:-1] + (binsx[1]-binsx[0])
binsy_center = binsy[:-1] + (binsy[1]-binsy[0])

popt_x, pcov_x = curve_fit(gauss, binsx_center,countx,p0=[1,0,100],nan_policy='omit')
popt_y, pcov_y = curve_fit(gauss, binsy_center,county,p0=[1,0,10],nan_policy='omit')

xx = np.linspace(min(binsx_center),max(binsx_center),1000)
yy = np.linspace(min(binsy_center),max(binsy_center),1000)
ax_Th.stairs(countx,binsx,orientation='vertical')
ax_Th.plot(xx,gauss(xx,*popt_x))
ax_Tv.plot(gauss(yy,*popt_y),yy)
ax_Tv.stairs(county,binsy,orientation='horizontal')
ax_Tv.invert_xaxis()

# AX_Z
countz, binsz = np.histogram(deltaz_tag, bins=bin_edges)
binsz_center = binsz[:-1] + (binsz[1]-binsz[0])
popt_z, pcov_z = curve_fit(gauss, binsz_center,countz,p0=[1,0,100],nan_policy='omit')
zz = np.linspace(min(binsz_center),max(binsz_center),1000)
ax_z.stairs(countz,binsz)
ax_z.plot(zz,gauss(zz,*popt_z))

L = 5*max(popt_x[2],popt_y[2])
ax_T.set_xlim((-L,L))
ax_T.set_ylim((-L,L))
ax_Tv.set_ylim((-L,L))
ax_Th.set_xlim((-L,L))
ax_z.set_xlim((-5*popt_z[2],5*popt_z[2]))
ax_Tv.set_ylabel(r'$\Delta y$  $[\mu m]$',fontsize=16)
ax_T.set_xlabel(r'$\Delta x$  $[\mu m]$',fontsize=16)
ax_z.set_xlabel(r'$\Delta z$  $[\mu m]$',fontsize=16)

ax_Th.set_title(rf"""Piano trasversale""", fontsize=23)
ax_Th.text(0,max(gauss(xx,*popt_x))/2, rf"""$\sigma_x$ = {abs(popt_x[2]):.2f} $\mu m$""", ha='center', va='center', fontsize=20)
ax_Tv.text(max(gauss(yy,*popt_y))/2,0, rf"""$\sigma_y$ = {abs(popt_y[2]):.2f} $\mu m$""", ha='center', va='center', rotation=90, fontsize=20)
ax_z.set_title(rf"""Longitudinale""", fontsize=23)
ax_z.text(0,max(gauss(zz,*popt_z))/2, rf"""$\sigma_z$ = {abs(popt_z[2]):.2f} $\mu m$""", ha='center', va='center', fontsize=20)

axes = fig1.get_axes()
for ax in axes:
    ax.grid(True, linestyle='--')
    ax.tick_params(axis='x',labelsize=16)
    ax.tick_params(axis='y',labelsize=16)

print("Figure 1: completed")

'''
FIGURA FINALE DELLE MISURE DELLA CPV
'''
def diff_Fit(x, A):
    return A*((PDF(x,1) - PDF(x,-1))/(PDF(x,1) + PDF(x,-1)))
fig = plt.figure(figsize=(10,10))
gs = gridspec.GridSpec(2, 1,
                       figure=fig,
                       height_ratios=[100,30],
                       hspace=0)
ax_up = fig.add_subplot(gs[0,0])
ax_res = fig.add_subplot(gs[1,0])

delta_T_B = Vertex_B[:,0]/(betagamma*c)
delta_T_Bbar = Vertex_Bbar[:,0]/(betagamma*c)

bin_edges = np.linspace(-15,15, 21)
countB, binsB = np.histogram(delta_T_B, bins=bin_edges)
countBbar, binsBbar = np.histogram(delta_T_Bbar, bins=bin_edges)
binsB_center = binsB[:-1] + np.diff(binsB)/2
binsBbar_center = binsBbar[:-1] + np.diff(binsBbar)/2

count_diff = (countB - countBbar)/(countB + countBbar)
sigma_diff = np.sqrt((4*countB*countBbar)/(countB + countBbar)**3)

countTB, binsTB = np.histogram(deltatB, bins=np.linspace(-15,15, 201))
countTBbar, binsTBbar = np.histogram(deltatBbar, bins=np.linspace(-15,15, 201))
binsTB_center = binsTB[:-1] + np.diff(binsTB)/2
binsTBbar_center = binsTBbar[:-1] + np.diff(binsTBbar)/2

count_diffT = (countTB - countTBbar)/(countTB + countTBbar)

ax_up.errorbar(binsB_center,countB/1.5,xerr=np.diff(binsB)/2,capsize=2, fmt='o', label=r'$N_{B^0}$', color='blue')
ax_up.errorbar(binsBbar_center,countBbar/1.5,xerr=np.diff(binsBbar)/2,capsize=2, fmt='o', label=r'$N_{\overline{B^0}}$', color='red')
ax_res.errorbar(binsB_center,count_diff,xerr=np.diff(binsB)/2,capsize=2, fmt='o', color='black')

ax_up.stairs(countTB/.15,binsTB, color='blue', alpha=0.4, label=r'$\Delta t_{B^0}$ sim.')
ax_up.stairs(countTBbar/.15,binsTBbar, color='red', alpha=0.4, label=r'$\Delta t_{\overline{B^0}}$ sim.')
ax_res.stairs(count_diffT,binsTB, color='gray')

tt = np.linspace(-15,15,1000)
ax_up.plot(tt, 4300*PDF(tt,1), linestyle='dashed', label=r'$f_{+}(\Delta t)$', color='blue')
ax_up.plot(tt, 5700*PDF(tt,-1), linestyle='dashed', label=r'$f_{-}(\Delta t)$', color='red')
ax_res.plot(tt,diff_Fit(tt, 0.75), linestyle='dashed', color='black')


ax_up.set_xlim([-7.5,7.5])
ax_res.set_xlim([-7.5,7.5])

ax_up.set_ylabel(r'Eventi/(1.5 $ps$)',fontsize=17)
ax_res.set_xlabel(r'$\Delta t$  $[ps]$',fontsize=17)
ax_res.set_ylabel(r'$\frac{N_{B^0} - N_{\overline{B^0}}}{N_{B^0} + N_{\overline{B^0}}}$',fontsize=20)

ax_up.tick_params(axis='x',labelsize=14)
ax_up.tick_params(axis='y',labelsize=14)
ax_res.tick_params(axis='x',labelsize=14)
ax_res.tick_params(axis='y',labelsize=14)

ax_up.grid(True,linestyle='--')
ax_res.grid(True,linestyle='--')

ax_up.legend(fontsize=14)

print("Figure 2: completed")

'''
PLOT DI FIGURE 3D DELLA GENERAZIONE DEGLI EVENTI
'''
fig0_3D = plt.figure(figsize=(10, 6))
ax = fig0_3D.add_subplot(111, projection='3d')

def draw_cylinder_x(radius, length, color, alpha=0.2, center_x=0):
    theta = np.linspace(0, 2*np.pi, 50)
    x = np.linspace(-length/2, length/2, 50) + center_x
    theta_grid, x_grid = np.meshgrid(theta, x)

    y_grid = radius * np.cos(theta_grid)
    z_grid = radius * np.sin(theta_grid)
    ax.plot_surface(x_grid, y_grid, z_grid, color=color, alpha=alpha, linewidth=1)

for r in R:
    r *= 1e4
    draw_cylinder_x(r, 4.4*r, center_x=0.5*r, color='gray')

def plot_points(points, color, label):
    for p in points:
        ax.scatter(p[0], p[1], p[2], color=color, label=label)
def plot_line(p0, p1, color):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=color)

for particle in Vectors:
    par = Vectors[particle]
    plot_points(par['mesure'], par['color'], par['label'])
    plot_line(par['pos0'], par['mesure'][-1], par['color'])

handles, labels = plt.gca().get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys())

ax.set_xlabel("Z [cm]")
ax.set_ylabel("X [cm]")
ax.set_zlabel("Y [cm]")
ax.view_init(elev=30, azim=45)

original_xticks = ax.get_xticks()
ax.set_xticks(original_xticks)
ax.set_xticklabels([f"{val:.2f}" for val in original_xticks / 1e4])
original_yticks = ax.get_yticks()
ax.set_yticks(original_yticks)
ax.set_yticklabels([f"{val:.2f}" for val in original_yticks / 1e4])
original_zticks = ax.get_zticks()
ax.set_zticks(original_zticks)
ax.set_zticklabels([f"{val:.2f}" for val in original_zticks / 1e4])

print("Figure 0 3D: completed")

fig1_3D = plt.figure(figsize=(8, 6))
ax1 = fig1_3D.add_subplot(111, projection='3d')

def plot_points(points, color, label):
    for p in points:
        ax1.scatter(p[0], p[1], p[2], color=color, label=label)
def plot_line(p0, p1, color, label, linestyle='-'):
    ax1.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], linestyle=linestyle, color=color, label=label, linewidth=4)

for particle in Vectors:
    par = Vectors[particle]
    plot_line(par['pos0'], par['track'][1]*50 + par['pos0'], par['color'], par['label'])
ax1.scatter(Btag[0], Btag[1], Btag[2], color="purple")
plot_line([0,0,0], Btag, 'purple', label=r'$B_{tag}$')
ax1.scatter(Bcp[0], Bcp[1], Bcp[2], color="orange")
plot_line([0,0,0], Bcp, 'orange', label=r'$B_{CP}$')
plot_line([-50,0,0], [max(Bcp[0],Btag[0]),0,0], color="gray", label=r'$\Upsilon(4S)$', linestyle='--')
ax1.scatter(0, 0, 0, color='gray')

ax1.set_xlabel("Z [μm]")
ax1.set_ylabel("X [μm]")
ax1.set_zlabel("Y [μm]")
ax1.view_init(elev=30, azim=45)

print("Figure 1 3D: completed")

plt.tight_layout()
plt.show()


'''
SALVATAGGIO DELLE IMMAGINI IN PNG
'''
def barra_salvataggio(n_salvate, totale=5):
    pieno = '█ '
    vuoto = '· '
    barra = pieno * n_salvate + vuoto * (totale - n_salvate)
    sys.stdout.write(f"\rSaved figure: | {barra}| {n_salvate}/{totale}")
    sys.stdout.flush()

if Save:
    n_save = 0
    barra_salvataggio(n_save)

    fig0.savefig('Immagini/risoluzione_Bcp.png', dpi=1200, transparent=True)
    n_save += 1
    barra_salvataggio(n_save)
    fig1.savefig('Immagini/risoluzione_Btag.png', dpi=1200, transparent=True)
    n_save += 1
    barra_salvataggio(n_save)
    fig.savefig('Immagini/misura_CPV.png', dpi=1200, transparent=True)
    n_save += 1
    #barra_salvataggio(n_save)
    #fig1_3D.savefig('Immagini/simulazione_evento_3D.png', dpi=1200, transparent=True)
    #n_save += 1
    #barra_salvataggio(n_save)
    #fig0_3D.savefig('Immagini/simulazione_misura_3D.png', dpi=1200, transparent=True)
    #n_save += 1
    #barra_salvataggio(n_save)



        

    

