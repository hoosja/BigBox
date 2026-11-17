import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs


def build_3d_laplacian(grid_size, bounds_mask):
    """
    3D Laplace-operátor építése véges különbségekkel tetszőleges geometriára.
    bounds_mask: boolean 3D tömb, ahol True = a poliéderen belül van a pont.
    """
    N = grid_size
    shape = (N, N, N)

    # Csak a testen belüli pontok kapnak indexet
    inner_indices = np.full(shape, -1, dtype=int)
    inside_pts = np.argwhere(bounds_mask)
    for idx, pt in enumerate(inside_pts):
        inner_indices[tuple(pt)] = idx

    num_pts = len(inside_pts)
    main_diag = np.zeros(num_pts)
    rows, cols, data = [], [], []

    # 7-pontos stencillel a 3D Laplace-operátorhoz
    for idx, (ix, iy, iz) in enumerate(inside_pts):
        neighbors_count = 0
        for dx, dy, dz in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]:
            nx, ny, nz = ix + dx, iy + dy, iz + dz
            if 0 <= nx < N and 0 <= ny < N and 0 <= nz < N:
                n_idx = inner_indices[nx, ny, nz]
                if n_idx != -1:  # Belül van
                    rows.append(idx)
                    cols.append(n_idx)
                    data.append(1.0)
                    neighbors_count += 1
        # Dirichlet peremfeltétel: a dobozon kívüli pontok értéke 0
        main_diag[idx] = -6.0

    rows.extend(range(num_pts))
    cols.extend(range(num_pts))
    data.extend(main_diag)

    # Ritka mátrix létrehozása
    H = -0.5 * sp.csr_matrix((data, (rows, cols)), shape=(num_pts, num_pts))
    return H, inner_indices, inside_pts

# Számítás elindítása a legkisebb sajátértékekre (alapállapot és első gerjesztett állapotok)
# H_matrix, indices, pts = build_3d_laplacian(grid_size=30, bounds_mask=icosahedron_mask)
# energies, wavefunctions = eigs(H_matrix, k=6, which='SR')