import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs
import trimesh
import pyvista as pv


def get_icosahedron_mesh():
    """Létrehoz egy egységsugarú gömbbe írható ikozaédert a trimesh segítségével."""
    # Ikozaéder csúcspontjai az aranymetszés (phi) alapján
    phi = (1 + np.sqrt(5)) / 2
    vertices = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]
    ], dtype=float)

    # Skálázás egységsugárra
    vertices /= np.linalg.norm(vertices[0])

    # Konvex burokból ikozaéder háló építése
    mesh = trimesh.convex.convex_hull(vertices)
    return mesh


def solve_particle_in_icosahedron(grid_res=45, num_eigs=5):
    """
    Kiszámítja az ikozaéderbe zárt elektron sajátértékeit és sajátfüggvényeit.
    grid_res: A 3D rács felbontása tengelyenként.
    num_eigs: A kiszámítandó legkisebb energiaszintek száma.
    """
    mesh = get_icosahedron_mesh()

    # 3D rács beállítása
    x = np.linspace(-1.1, 1.1, grid_res)
    y = np.linspace(-1.1, 1.1, grid_res)
    z = np.linspace(-1.1, 1.1, grid_res)
    dx = x[1] - x[0]

    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    pts = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T

    # Ellenőrizzük, mely rácspontok esnek az ikozaéderen belülre
    inside_mask = mesh.contains(pts).reshape((grid_res, grid_res, grid_res))

    # Belül lévő pontok indexelése (a Dirchlet peremfeltétel miatt a külső pontok kivannak hagyva)
    inner_indices = np.full((grid_res, grid_res, grid_res), -1, dtype=int)
    inside_pts_coords = np.argwhere(inside_mask)

    for idx, (ix, iy, iz) in enumerate(inside_pts_coords):
        inner_indices[ix, iy, iz] = idx

    num_inside = len(inside_pts_coords)
    print(f"Rács felbontása: {grid_res}x{grid_res}x{grid_res}")
    print(f"Ikozaéderen belüli rácspontok száma: {num_inside}")

    # 3D Laplace operátor felépítése (7-pontos véges különbség stencil)
    rows, cols, data = [], [], []
    main_diag = np.zeros(num_inside)

    directions = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]

    for idx, (ix, iy, iz) in enumerate(inside_pts_coords):
        for dx_i, dy_i, dz_i in directions:
            nx, ny, nz = ix + dx_i, iy + dy_i, iz + dz_i
            if 0 <= nx < grid_res and 0 <= ny < grid_res and 0 <= nz < grid_res:
                n_idx = inner_indices[nx, ny, nz]
                if n_idx != -1:  # Szomszédos pont is a testen belül van
                    rows.append(idx)
                    cols.append(n_idx)
                    data.append(1.0 / (dx ** 2))
        main_diag[idx] = -6.0 / (dx ** 2)

    rows.extend(range(num_inside))
    cols.extend(range(num_inside))
    data.extend(main_diag)

    # Laplace-mátrix (L)
    L = sp.csr_matrix((data, (rows, cols)), shape=(num_inside, num_inside))

    # Hamilton-operátor: H = -1/2 * L (atomszerkezeti egységekben: hbar=1, m=1)
    H = -0.5 * L

    print("Sajátértékek számítása...")
    # Legkisebb sajátértékek keresése (which='SR' -> Smallest Real part)
    energies, vecs = eigs(H, k=num_eigs, which='SR')

    # Rendezzük az energiákat növekvő sorrendbe
    sort_idx = np.argsort(energies.real)
    energies = energies.real[sort_idx]
    vecs = vecs.real[:, sort_idx]

    return mesh, (X, Y, Z), inside_mask, inner_indices, inside_pts_coords, energies, vecs


# 1. Számítás futtatása
mesh, grid_coords, inside_mask, inner_indices, inside_pts, energies, vecs = solve_particle_in_icosahedron(
    grid_res=40, num_eigs=5
)

print("\n--- KISZÁMÍTOTT ENERGIASZINTEK (Atomi Egységekben) ---")
for i, E in enumerate(energies):
    print(f"E_{i + 1} = {E:.4f}")

# 2. Hullámfüggvény és Elektron-sűrűség rekonstruálása a 3D rácson (pl. az alapállapotra: state_idx=0)
state_idx = 0  # 0 = Alapállapot, 1 = Első gerjesztett állapot
psi_3d = np.zeros(inside_mask.shape)

for idx, (ix, iy, iz) in enumerate(inside_pts):
    psi_3d[ix, iy, iz] = vecs[idx, state_idx]

# Elektron-sűrűség: |psi|^2
density_3d = psi_3d ** 2
density_3d /= np.max(density_3d)  # Normalizálás 0 és 1 közé a megjelenítéshez

# 3. Vizualizáció PyVista használatával
X, Y, Z = grid_coords
grid = pv.StructuredGrid(X, Y, Z)
grid["density"] = density_3d.flatten(order="F")

# PyVista plotter beállítása
plotter = pv.Plotter(window_size=[1000, 800])
plotter.set_background("white")

# Ikozaéder keret / átlátszó felület megjelenítése
pv_mesh = pv.wrap(mesh)
plotter.add_mesh(pv_mesh, color="gray", opacity=0.15, show_edges=True, edge_color="black")

# Izofelület (isosurface) hozzáadása az elektron-sűrűséghez
contours = grid.contour(isosurfaces=[0.1, 0.4, 0.7], scalars="density")
plotter.add_mesh(contours, cmap="viridis", opacity=0.75, smooth_shading=True)

plotter.add_title(f"Ikozaéderbe zárt elektron - Állapot #{state_idx + 1}\nEnergia: {energies[state_idx]:.4f} a.u.",
                  color="black")
plotter.add_axes()

# Megjelenítés
plotter.show()