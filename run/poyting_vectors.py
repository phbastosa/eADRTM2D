import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal.windows import tukey


def load_binary_2d(path: str, nx: int = 501, nz: int = 201, dtype=np.float32) -> np.ndarray:
    """Load a Fortran-ordered 2D binary field of shape (nz, nx)."""
    return np.fromfile(path, dtype=dtype, count=nx * nz).reshape([nz, nx], order="F")


def load_elastic_snapshot(
    folder: str = "../outputs/snapshots/",
    prefix: str = "snapshot_",
    suffix: str = "_step900_201x501_shot_1.bin",
    nx: int = 501,
    nz: int = 201,
):
    """Load Fortran-ordered float32 snapshots for Vx, Vz, Txx, Txz, Tzz, and Ps."""
    vx = load_binary_2d(os.path.join(folder, f"{prefix}Vx{suffix}"), nx=nx, nz=nz)
    vz = load_binary_2d(os.path.join(folder, f"{prefix}Vz{suffix}"), nx=nx, nz=nz)
    txx = load_binary_2d(os.path.join(folder, f"{prefix}Txx{suffix}"), nx=nx, nz=nz)
    txz = load_binary_2d(os.path.join(folder, f"{prefix}Txz{suffix}"), nx=nx, nz=nz)
    tzz = load_binary_2d(os.path.join(folder, f"{prefix}Tzz{suffix}"), nx=nx, nz=nz)
    pressure = load_binary_2d(os.path.join(folder, f"{prefix}Ps{suffix}"), nx=nx, nz=nz)
    return vx, vz, txx, txz, tzz, pressure


def shift_half_cell_x(field: np.ndarray, direction: str = "minus") -> np.ndarray:
    """Shift a 2D array (nz x nx) by -0.5*dx ('minus') or +0.5*dx ('plus') along x."""
    out = np.empty_like(field)
    if direction == "minus":
        out[:, :-1] = 0.5 * (field[:, :-1] + field[:, 1:])
        out[:, -1] = field[:, -1]
    elif direction == "plus":
        out[:, 1:] = 0.5 * (field[:, :-1] + field[:, 1:])
        out[:, 0] = field[:, 0]
    else:
        raise ValueError("direction must be 'minus' or 'plus'")
    return out


def shift_half_cell_z(field: np.ndarray, direction: str = "minus") -> np.ndarray:
    """Shift a 2D array (nz x nx) by -0.5*dz ('minus') or +0.5*dz ('plus') along z."""
    out = np.empty_like(field)
    if direction == "minus":
        out[:-1, :] = 0.5 * (field[:-1, :] + field[1:, :])
        out[-1, :] = field[-1, :]
    elif direction == "plus":
        out[1:, :] = 0.5 * (field[:-1, :] + field[1:, :])
        out[0, :] = field[0, :]
    else:
        raise ValueError("direction must be 'minus' or 'plus'")
    return out


def align_virieux_centered_linear(vx, vz, txx, txz, tzz, pressure=None):
    """
    Align Vx (+0.5 dx), Vz (+0.5 dz), and Txz (+0.5 dx, +0.5 dz) onto the
    centered normal-stress (Txx, Tzz) grid via linear averaging.
    """
    vx_c = shift_half_cell_x(vx, "minus")
    vz_c = shift_half_cell_z(vz, "minus")
    txz_c = shift_half_cell_z(shift_half_cell_x(txz, "minus"), "minus")
    return vx_c, vz_c, txx, txz_c, tzz, pressure


def make_2d_taper(nz: int, nx: int, alpha_z: float = 0.08, alpha_x: float = 0.08) -> np.ndarray:
    """Smooth 2D Tukey taper to suppress FFT periodic edge artifacts."""
    wz = tukey(nz, alpha=alpha_z)
    wx = tukey(nx, alpha=alpha_x)
    return np.outer(wz, wx)


def separate_ps_hilbert_2d(
    vx: np.ndarray,
    vz: np.ndarray,
    dx: float = 10.0,
    dz: float = 10.0,
    taper_alpha: tuple[float, float] | None = (0.08, 0.08),
    eps: float = 1e-12,
):
    """
    Separate 2D particle velocity (vx, vz) into P-wave (vx_p, vz_p) and
    S-wave (vx_s, vz_s) vector wavefields using 2D Hilbert / Riesz multipliers.
    """
    nz, nx = vx.shape

    if taper_alpha is not None:
        taper = make_2d_taper(nz, nx, alpha_z=taper_alpha[0], alpha_x=taper_alpha[1])
        vx_in = vx * taper
        vz_in = vz * taper
    else:
        vx_in = vx
        vz_in = vz

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=dz)
    KX, KZ = np.meshgrid(kx, kz)
    k_mag = np.sqrt(KX**2 + KZ**2) + eps

    rx = -1j * (KX / k_mag)
    rz = -1j * (KZ / k_mag)

    Vx_k = np.fft.fft2(vx_in)
    Vz_k = np.fft.fft2(vz_in)

    Vx_p_k = -((rx * rx) * Vx_k + (rx * rz) * Vz_k)
    Vz_p_k = -((rx * rz) * Vx_k + (rz * rz) * Vz_k)
    Vx_p_k[0, 0] = 0.0
    Vz_p_k[0, 0] = 0.0

    vx_p = np.real(np.fft.ifft2(Vx_p_k))
    vz_p = np.real(np.fft.ifft2(Vz_p_k))

    vx_s = vx_in - vx_p
    vz_s = vz_in - vz_p

    return (vx_p, vz_p), (vx_s, vz_s)


def normalize_2d(px: np.ndarray, pz: np.ndarray, eps: float = 1e-12):
    mag = np.hypot(px, pz)
    ux = np.where(mag > eps, px / (mag + eps), 0.0)
    uz = np.where(mag > eps, pz / (mag + eps), 0.0)
    return ux, uz, mag


def compute_ps_poynting_from_stresses(
    vx_p: np.ndarray,
    vz_p: np.ndarray,
    vx_s: np.ndarray,
    vz_s: np.ndarray,
    txx: np.ndarray,
    txz: np.ndarray,
    tzz: np.ndarray,
    pressure: np.ndarray | None = None,
):
    """Compute P and S Poynting vectors using stress/pressure fields and separated velocities."""
    p_field = pressure if pressure is not None else -0.5 * (txx + tzz)
    px_p = p_field * vx_p
    pz_p = p_field * vz_p

    p_hydro = -0.5 * (txx + tzz)
    sxx = txx + p_hydro
    szz = tzz + p_hydro
    px_s = -(sxx * vx_s + txz * vz_s)
    pz_s = -(txz * vx_s + szz * vz_s)

    ux_p, uz_p, mag_p = normalize_2d(px_p, pz_p)
    ux_s, uz_s, mag_s = normalize_2d(px_s, pz_s)
    return (px_p, pz_p, ux_p, uz_p, mag_p), (px_s, pz_s, ux_s, uz_s, mag_s)


def plot_velocity_pressure_and_ps(
    vp: np.ndarray,
    pressure: np.ndarray,
    vx_p: np.ndarray,
    vz_p: np.ndarray,
    ux_p: np.ndarray,
    uz_p: np.ndarray,
    mag_p: np.ndarray,
    vx_s: np.ndarray,
    vz_s: np.ndarray,
    ux_s: np.ndarray,
    uz_s: np.ndarray,
    mag_s: np.ndarray,
    dx: float = 10.0,
    dz: float = 10.0,
    stride: int = 10,
    thresh_frac: float = 0.05,
    p_alpha: float = 0.6,
    snapshot_label: float = 200 * 1e-3,
    save_path: str | None = None,
):
    nz, nx = vp.shape
    x = np.arange(nx) * dx
    z = np.arange(nz) * dz
    X, Z = np.meshgrid(x, z)

    xs = X[::stride, ::stride]
    zs = Z[::stride, ::stride]

    speed_p = np.hypot(vx_p, vz_p)
    speed_s = np.hypot(vx_s, vz_s)

    mask_p = (mag_p >= thresh_frac * np.max(mag_p)) if np.max(mag_p) > 0 else np.zeros_like(mag_p, dtype=bool)
    mask_s = (mag_s >= thresh_frac * np.max(mag_s)) if np.max(mag_s) > 0 else np.zeros_like(mag_s, dtype=bool)

    p_max = np.max(np.abs(pressure)) if np.max(np.abs(pressure)) > 0 else 1.0
    extent = [x[0], x[-1], z[-1], z[0]]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True)

    # 1. Velocity model (Vp) + Pressure wavefield (alpha=0.6)
    ax = axes[0]
    im_vp = ax.imshow(vp, extent=extent, cmap="jet", aspect="auto")
    im_ps = ax.imshow(
        pressure,
        extent=extent,
        cmap="Greys",
        vmin=-p_max,
        vmax=p_max,
        alpha=p_alpha,
        aspect="auto",
    )
    ax.set_ylabel("Depth z (m)")
    fig.colorbar(im_vp, ax=ax, fraction=0.025, pad=0.02, label="Vp (m/s)")

    # 2. Pure P wavefield + normalized P Poynting vectors
    ax = axes[1]
    im_p = ax.imshow(speed_p, extent=extent, cmap="Blues", aspect="auto")
    ax.quiver(
        xs,
        zs,
        np.where(mask_p[::stride, ::stride], ux_p[::stride, ::stride], np.nan),
        np.where(mask_p[::stride, ::stride], uz_p[::stride, ::stride], np.nan),
        color="crimson",
        angles="xy",
        scale_units="xy",
        scale=0.012,
        width=0.002,
    )
    ax.set_ylabel("Depth z (m)")
    fig.colorbar(im_p, ax=ax, fraction=0.025, pad=0.02, label=f"|v_P| [{snapshot_label}]")

    # 3. Pure S wavefield + normalized S Poynting vectors
    ax = axes[2]
    im_s = ax.imshow(speed_s, extent=extent, cmap="Oranges", aspect="auto")
    ax.quiver(
        xs,
        zs,
        np.where(mask_s[::stride, ::stride], ux_s[::stride, ::stride], np.nan),
        np.where(mask_s[::stride, ::stride], uz_s[::stride, ::stride], np.nan),
        color="navy",
        angles="xy",
        scale_units="xy",
        scale=0.012,
        width=0.002,
    )
    ax.set_xlabel("Distance x (m)")
    ax.set_ylabel("Depth z (m)")
    fig.colorbar(im_s, ax=ax, fraction=0.025, pad=0.02, label=f"|v_S| [{snapshot_label}]")

    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.show()


if __name__ == "__main__":
    nx = 501
    nz = 201
    dx, dz = 10.0, 10.0

    vp_path = "../inputs/models/test_vp.bin"
    folder = "../outputs/snapshots/"
    prefix = "snapshot_"
    shot = 1
    steps = [1400]  # Add more steps as the wavefield progresses, e.g. [600, 900, 1200]

    vp = load_binary_2d(vp_path, nx=nx, nz=nz, dtype=np.float32)

    for step in steps:
        suffix = f"_step{step}_{nz}x{nx}_shot_{shot}.bin"
        snapshot_label = f"Step {step} (Shot {shot})"

        vx, vz, txx, txz, tzz, pressure = load_elastic_snapshot(
            folder=folder, prefix=prefix, suffix=suffix, nx=nx, nz=nz
        )

        # 1. Align staggered-grid fields via linear averaging
        vx_c, vz_c, txx_c, txz_c, tzz_c, p_c = align_virieux_centered_linear(
            vx, vz, txx, txz, tzz, pressure=pressure
        )

        # 2. Separate P and S modes via 2D Hilbert / Riesz transform
        (vx_p, vz_p), (vx_s, vz_s) = separate_ps_hilbert_2d(
            vx_c, vz_c, dx=dx, dz=dz, taper_alpha=(0.08, 0.08)
        )

        # 3. Compute normalized P and S Poynting vectors
        (_, _, ux_p, uz_p, mag_p), (_, _, ux_s, uz_s, mag_s) = compute_ps_poynting_from_stresses(
            vx_p, vz_p, vx_s, vz_s, txx_c, txz_c, tzz_c, pressure=p_c
        )

        # 4. Plot Vp + Pressure (alpha=0.6), Pure P, and Pure S with step labels
        plot_velocity_pressure_and_ps(
            vp=vp,
            pressure=p_c,
            vx_p=vx_p,
            vz_p=vz_p,
            ux_p=ux_p,
            uz_p=uz_p,
            mag_p=mag_p,
            vx_s=vx_s,
            vz_s=vz_s,
            ux_s=ux_s,
            uz_s=uz_s,
            mag_s=mag_s,
            dx=dx,
            dz=dz,
            stride=10,
            thresh_frac=0.05,
            p_alpha=0.6,
            snapshot_label=snapshot_label,
            save_path=f"../outputs/figures/eadrtm_step{step}_shot{shot}.png",
        )