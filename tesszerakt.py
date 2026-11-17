import numpy as np
import pyvista as pv


def tesseract_psi_rotated(x, y, z, w, theta, nx=2, ny=1, nz=1, nw=2, L=1.0):
    """
    Kiszámítja a 4D hullámfüggvényt az xw-síkban theta szöggel elforgatott koordinátákra.
    """
    # A doboz középpontja (forgatás e körül)
    c = L / 2.0

    # Koordináták eltolása a középpontba
    xc, yc, zc, wc = x - c, y - c, z - c, w - c

    # Inverse 4D xw-rotációs mátrix alkalmazása (transzformáció vissza az eredeti tengelyekre)
    rad = np.radians(theta)
    cos_t, sin_t = np.cos(rad), np.sin(rad)

    x_orig = cos_t * xc - sin_t * wc + c
    y_orig = yc + c
    z_orig = zc + c
    w_orig = sin_t * xc + cos_t * wc + c

    # Peremfeltétel: a 4D dobozon kívül a hullámfüggvény 0
    inside_mask = (
            (x_orig >= 0) & (x_orig <= L) &
            (y_orig >= 0) & (y_orig <= L) &
            (z_orig >= 0) & (z_orig <= L) &
            (w_orig >= 0) & (w_orig <= L)
    )

    # Analitikus doboz hullámfüggvény az eredeti koordináta-rendszerben
    psi = ((2.0 / L) ** 2 *
           np.sin(nx * np.pi * x_orig / L) *
           np.sin(ny * np.pi * y_orig / L) *
           np.sin(nz * np.pi * z_orig / L) *
           np.sin(nw * np.pi * w_orig / L))

    return np.where(inside_mask, psi, 0.0)


# --- 1. RÁCS ÉS BEÁLLÍTÁSOK ---
L = 1.0
grid_res = 35  # 3D rács felbontása (x, y, z)
nx, ny, nz, nw = 2, 1, 1, 2  # Aszimmetrikus gerjesztett állapot a jó láthatóságért

x = np.linspace(0, L, grid_res)
y = np.linspace(0, L, grid_res)
z = np.linspace(0, L, grid_res)
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

grid = pv.StructuredGrid(X, Y, Z)

# --- 2. INTERAKTÍV PYVISTA VIZUALIZÁCIÓ ---
plotter = pv.Plotter(window_size=[1000, 850])
plotter.set_background("white")

# Referencia 3D doboz keret
box_outline = pv.Cube(center=(L / 2, L / 2, L / 2), x_length=L, y_length=L, z_length=L)
plotter.add_mesh(box_outline, color="black", style="wireframe", line_width=1.5)

# Globális állapotok a csúszkákhoz
current_state = {"theta": 0.0, "w_val": L / 2.0}


def update_visualization():
    """Újraszámolja a sűrűséget és frissíti a 3D izofelületeket."""
    theta = current_state["theta"]
    w_val = current_state["w_val"]

    # 4D rotált hullámfüggvény és sűrűség kiszámítása az adott w-szeletben
    psi = tesseract_psi_rotated(X, Y, Z, w_val, theta=theta, nx=nx, ny=ny, nz=nz, nw=nw, L=L)
    density = psi ** 2

    max_dens = (2.0 / L) ** 4
    normalized_density = density / max_dens
    grid["density"] = normalized_density.flatten(order="F")

    plotter.remove_actor("isosurface")

    if np.max(normalized_density) > 0.02:
        contours = grid.contour(isosurfaces=[0.1, 0.35, 0.65], scalars="density")
        plotter.add_mesh(contours, cmap="plasma", opacity=0.75, smooth_shading=True, name="isosurface")


def on_theta_change(value):
    current_state["theta"] = value
    update_visualization()


def on_w_change(value):
    current_state["w_val"] = value
    update_visualization()


# Csúszka 1: 4D xw-sík forgatás (0° - 360°)
plotter.add_slider_widget(
    callback=on_theta_change,
    rng=[0.0, 360.0],
    value=0.0,
    title="xw-sík forgatás (fok)",
    pointa=(0.05, 0.12),
    pointb=(0.35, 0.12),
    style='modern'
)

# Csúszka 2: 4. dimenzió w-szeletelés
plotter.add_slider_widget(
    callback=on_w_change,
    rng=[0.01, L - 0.01],
    value=L / 2.0,
    title="4. Dimenzió szelet (w)",
    pointa=(0.05, 0.04),
    pointb=(0.35, 0.04),
    style='modern'
)

plotter.add_title(
    f"4D Rotált Tesszerakt Elektron-sűrűség\nÁllapot: ({nx},{ny},{nz},{nw})",
    color="black",
    font_size=11
)
plotter.add_axes()

# Kezdeti kirajzolás
update_visualization()
plotter.show()