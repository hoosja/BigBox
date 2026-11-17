# Dobozba zárt elektron 1D ben, potencialis E=0
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
import matplotlib
matplotlib.use('TkAgg')
from numpy import ndarray, dtype, float64

# Fizikai konstansok (SI)
hvonas=1.05457181e-34 #Js
m_e=9.1093837015e-31 #Kg
# m_e=1.0
eV=1.602176634e-19  #J
# eV=1.0

# Paraméterrek
L=1.0e-10 # doboz hossza (m)
N=200     # ábrázolt pontok száma
num_states=3 # állapotok száma (n*pi) fázisú hullámfüggvény ahol n egész szám és őt adjuk meg

# deriválás
x=np.linspace(0,L,N+2)
x_int=x[1:-1]
dx=x_int[1]-x_int[0]

# Potenciális paraméterek
V0 = 10000*eV       # pl. 10 keV magas gát
x0 = L/2            # gát közepe
sigma = 0.1*L       # gát szélessége (Gauss sigma)

# Téglalap potenciál paraméterek
V0_rect = 10000*eV  # téglalap gát magasság
w_frac = 0.2        # téglalap gát szélessége L egységben (w = w_frac * L)
# Megjegyzés: a gát közepe x0 marad (L/2)

# Gauss-potenciál a belső pontokon
def gaussian_barrier(x_int, V0, x0, sigma):
    return V0 * np.exp( - (x_int - x0)**2 / (2 * sigma**2) )

# Téglalap potenciál a belső pontokon
def rectangular_barrier(x_int, V0_rect, x0, w):
    left = x0 - w/2.0
    right = x0 + w/2.0
    mask = (x_int >= left) & (x_int <= right)
    V_int = np.zeros_like(x_int)
    V_int[mask] = V0_rect
    return V_int

# Aktív potenciál mód: Gauss vagy Téglalap
potential_mode = "Gauss"

# diagonális potenciálmátrix (kezdeti Gauss)
V_int = gaussian_barrier(x_int, V0, x0, sigma)
V = np.diag(V_int)

# matrix
diag=np.full(N,-2.0)
off=np.full(N-1,1.0)
D2=(np.diag(diag)+np.diag(off,1)+np.diag(off,-1)) /dx**2

# Kinetikus energia operátora
T=-(hvonas**2) / (2*m_e) *D2

# Hamilton operátor
H=T+V

# sajátértékek
eigvals, eigvecs=la.eigh(H)

# kiválasztjuk az első num_states
E_numerical_J=eigvals[:num_states]
E_numerical_eV=E_numerical_J /eV
psi_int=eigvecs[:,:num_states]

# normalizálás
psi=np.zeros((N+2, num_states))
for i in range(num_states):
    norm=np.sqrt(np.sum(psi_int[:,i]**2))
    psi_int[:,i]/=norm
    # fázis rögzítése hahaa
    if psi_int[0, i] < 0:
        psi_int[:, i] *= -1.0
    psi[1:-1,i]=psi_int[:,i]

# Analitikus megoldásból
n_vals=np.arange(1,num_states+1)
E_analitic_J=(n_vals**2*np.pi**2*hvonas**2)/(2.0*m_e*L**2)
E_analitic_eV=E_analitic_J/eV

# kiírás: numerikus vs analitikus
print(f"Doboz hossza L={L:.3e} m, pontok száma M={N}, dx={dx:.3e} m")
print("\nn  E_numeric (eV)   E_analytic (eV)")
for i in range(num_states):
    print(f"{i+1:2d} {E_numerical_eV[i]:12.6f} {E_analitic_eV[i]:12.6f}")

# ábra: első néhány hullámfüggvény (függőlegesen eltolva az energiákal)
plt.figure(figsize=(6,9))
for i in range(num_states):
    plt.plot(x,
             psi[:,i]+1.0*i,
             label=f"n={i+1}, E={E_numerical_eV[i]:4f}eV")

# Ábra újracsinálása csúszkákhoz
fig, ax = plt.subplots(figsize=(6,12))

plt.subplots_adjust(left=0.15, bottom=0.35)

# Kezdeti hullámfüggvények
lines = []
for i in range(num_states):
    line, = ax.plot(x, psi[:,i]+1.0*i, label=f"n={i+1}, E={E_numerical_eV[i]:.2f} eV")
    lines.append(line)

ax.set_xlabel("x(m)")
ax.set_ylabel("ψ")
ax.grid(True)
ax.legend()

# slideok
ax_V0    = plt.axes([0.15, 0.30, 0.7, 0.03])
ax_sigma = plt.axes([0.15, 0.25, 0.7, 0.03])
ax_N     = plt.axes([0.15, 0.20, 0.7, 0.03])
ax_L     = plt.axes([0.15, 0.15, 0.7, 0.03])
# téglalap gát paraméterek
ax_V0r   = plt.axes([0.15, 0.10, 0.7, 0.03])
ax_wr    = plt.axes([0.15, 0.05, 0.7, 0.03])
# potenciál mód választó (RadioButtons)
ax_mode  = plt.axes([0.02, 0.65, 0.10, 0.12])

slider_V0    = Slider(ax_V0,    "V0 (eV)",      0, 20000, valinit=V0/eV)
slider_sigma = Slider(ax_sigma, "sigma (L)",    0.01, 0.3, valinit=sigma/L)

# N integer csúszka (10..200)
slider_N     = Slider(ax_N,     "N",            10, 200, valinit=N, valstep=1)
# L csúszka (összemérhető a kezdetivel: 0.5e-10 .. 2.0e-10)
slider_L     = Slider(ax_L,     "L (m)",        0.5e-10, 2.0e-10, valinit=L)

# Téglalap gát csúszkák: magasság és szélesség (0.02..0.5 L)
slider_V0r   = Slider(ax_V0r,   "V0_rect (eV)", 0, 20000, valinit=V0_rect/eV)
slider_wr    = Slider(ax_wr,    "szélesség (a)",    0.02, 0.5, valinit=w_frac)

# Potenciál mód választás hahaha
radio_mode = RadioButtons(ax_mode, ("Gauss", "Téglalap"), active=0)

# függvény
def ujraszamol():
    # aktuális paraméterek
    V0_new      = slider_V0.val * eV
    sigma_new   = slider_sigma.val * slider_L.val  # sigma arány L-hez
    N_new       = int(slider_N.val)
    L_new       = slider_L.val
    V0r_new     = slider_V0r.val * eV
    w_frac_new  = slider_wr.val
    x0_new      = L_new / 2.0
    w_new       = w_frac_new * L_new

    # új rács
    x = np.linspace(0, L_new, N_new + 2)
    x_int = x[1:-1]
    dx = x_int[1] - x_int[0]

    # második derivált mátrix
    diag = np.full(N_new, -2.0)
    off  = np.full(N_new - 1, 1.0)
    D2 = (np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)) / dx**2

    # kinetikus energia operátor
    T = -(hvonas**2) / (2*m_e) * D2

    # potenciál mód szerint
    mode = radio_mode.value_selected
    if mode == "Gauss":
        V_int_new = gaussian_barrier(x_int, V0_new, x0_new, sigma_new)
    else:
        V_int_new = rectangular_barrier(x_int, V0r_new, x0_new, w_new)

    V_new = np.diag(V_int_new)
    H_new = T + V_new

    # sajátértékek és sajátfüggvények
    eigvals_new, eigvecs_new = la.eigh(H_new)
    E_new = eigvals_new[:num_states] / eV
    psi_int_new = eigvecs_new[:, :num_states]

    # normalizálás + fázis rögzítése
    psi_new = np.zeros((N_new + 2, num_states))
    for i in range(num_states):
        psi_int_new[:, i] /= np.sqrt(np.sum(psi_int_new[:, i]**2))
        if psi_int_new[0, i] < 0:
            psi_int_new[:, i] *= -1.0
        psi_new[1:-1, i] = psi_int_new[:, i]

    # plot frissítése: x tengely és görbék adatainak frissítése
    # először állítsuk át az x-limiteket
    ax.set_xlim(0, L_new)

    # mivel N változhat, az adathossz is.
    # Ha a mintaszám változik, set_data kezeli.
    for i in range(num_states):
        lines[i].set_xdata(x)
        lines[i].set_ydata(psi_new[:, i] + 1.0*i)
        lines[i].set_label(f"n={i+1}, E={E_new[i]:.2f} eV")

    ax.legend()
    fig.canvas.draw_idle()

def update(val):
    ujraszamol()

# Csúszkák
slider_V0.on_changed(update)
slider_sigma.on_changed(update)
slider_N.on_changed(update)
slider_L.on_changed(update)
slider_V0r.on_changed(update)
slider_wr.on_changed(update)

# kapcsold át
def valtozott_mode(label):
    ujraszamol()
radio_mode.on_clicked(valtozott_mode)

plt.xlabel("x(m)")
plt.ylabel("ψ")
plt.legend()
plt.grid(True)
plt.tight_layout()

def energy(N_list):
    E_levels = [[] for _ in range(num_states)]

    for N_test in N_list:
        x = np.linspace(0, L, N_test + 2)
        x_int = x[1:-1]
        dx = x_int[1] - x_int[0]

        # Potenciál a jelenlegi paraméterekkel (V0 és sigma csúszka szerint)
        # az energy() a pillanatnyi L, V0, sigma és mód alapján számol
        # Potenciál mód ellenőrzése
        mode = radio_mode.value_selected
        if mode == "Gauss":
            V_int_local = gaussian_barrier(x_int, slider_V0.val * eV, L/2.0, slider_sigma.val * L)
        else:
            w_local = slider_wr.val * L
            V_int_local = rectangular_barrier(x_int, slider_V0r.val * eV, L/2.0, w_local)

        V_local = np.diag(V_int_local)

        #mátrix
        diag = np.full(N_test, -2.0)
        off  = np.full(N_test - 1, 1.0)
        D2 = (np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)) / dx**2

        # Kinetikus energia operátor
        T_local = -(hvonas**2) / (2*m_e) * D2

        # Hamilton
        H_local = T_local + V_local

        eigvals_local, eigvecs_local = la.eigh(H_local)
        for n in range(num_states):
            E_levels[n].append(eigvals_local[n] / eV)

    return np.array(E_levels)

# N értékek amiken végigmegyünk
N_values = np.arange(20, 400, 20)

E_levels=energy(N_values)

# Plot
plt.figure(figsize=(7,5))
for n in range(num_states):
    plt.plot(N_values, E_levels[n],'-', label=f"n={n+1}")

plt.xlabel("Kvadratúra pontok száma N")
plt.ylabel("Energia (eV)")
plt.title("Konvergencia: E(N) → pontos energia")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()