import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

# Fizikai konstansok (SI - megegyezik a te kódoddal)
hvonas = 1.05457181e-34  # J*s
m_e = 9.1093837015e-31  # kg
eV = 1.602176634e-19  # J


def build_1d_D2(N, L):
    """A te 1D-s D2 mátrixod ritka mátrixos formában."""
    dx = L / (N + 1)
    diag = np.full(N, -2.0)
    off = np.full(N - 1, 1.0)
    D2 = sp.diags([off, diag, off], [-1, 0, 1], format="csr") / (dx ** 2)
    return D2


def octahedron_mask(X, Y, Z, R):
    """Szabályos oktaéder geometriai maszkja: |x| + |y| + |z| < R"""
    return (np.abs(X) + np.abs(Y) + np.abs(Z)) < R


def solve_3d_polyhedron(N, L=2.0e-10, num_states=6, V0_eV=0.0):
    """
    A te 1D-s módszered 3D-s kiterjesztése Kronecker-összeggel és geometriai maszkkal.
    """
    # 1. Rács felépítése (a te x_int logikád 3D-ben)
    coords = np.linspace(-L / 2, L / 2, N + 2)[1:-1]
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')

    # 2. 3D Laplace operátor Kronecker-összeggel az 1D-s D2-ből
    D2_1d = build_1d_D2(N, L)
    I_1d = sp.eye(N, format="csr")
    Laplace_3d = (sp.kron(D2_1d, sp.kron(I_1d, I_1d)) +
                  sp.kron(I_1d, sp.kron(D2_1d, I_1d)) +
                  sp.kron(I_1d, sp.kron(I_1d, D2_1d)))

    # 3. Kinetikus energia operátor (ugyanaz a képlet, mint 1D-ben)
    T = -(hvonas ** 2) / (2 * m_e) * Laplace_3d

    # 4. Opcionális belső potenciál (pl. központi Gauss-gát, mint a kódodban)
    sigma = 0.1 * L
    V_3d = (V0_eV * eV) * np.exp(-(X ** 2 + Y ** 2 + Z ** 2) / (2 * sigma ** 2))
    V = sp.diags(V_3d.ravel(), format="csr")

    H = T + V

    # 5. Peremfeltétel érvényesítése: csak a poliéderen belüli pontokat tartjuk meg
    mask = octahedron_mask(X, Y, Z, R=L / 2).ravel()
    H_inside = H[mask][:, mask]

    # 6. Sajátértékek (eigh helyett ritka mátrixos eigsh)
    eigvals, eigvecs = spla.eigsh(H_inside, k=num_states, which='SM')
    idx = np.argsort(eigvals)
    E_eV = eigvals[idx] / eV

    return E_eV, np.sum(mask)


# --- KONVERGENCIA VIZSGÁLAT (a te energy(N_list) függvényed 3D-re) ---
N_values = [12, 16, 20, 24, 28, 32]
E_levels = []

print("N   Belső pontok   E_1 (eV)     E_2,3,4 (degenerált, eV)")
for N_test in N_values:
    E_eV, pts = solve_3d_polyhedron(N_test, L=2.0e-10, num_states=4, V0_eV=0.0)
    E_levels.append(E_eV)
    print(f"{N_test:2d}  {pts:11d}   {E_eV[0]:10.4f}   {E_eV[1]:.4f}, {E_eV[2]:.4f}, {E_eV[3]:.4f}")

E_levels = np.array(E_levels)

# Konvergencia ábrázolása (a te ábrád mintájára)
plt.figure(figsize=(7, 5))
for n in range(4):
    plt.plot(N_values, E_levels[:, n], 'o-', label=f"Állapot #{n + 1}")

plt.xlabel("Rácsfelbontás tengelyenként (N)")
plt.ylabel("Energia (eV)")
plt.title("3D Oktaéder konvergencia: E(N) → pontos energia")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()