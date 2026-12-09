import numpy as np

OMEGA = 7.2921e-5
EARTH_RADIUS = 6371229.0
R_D = 287.05
G = 9.80665
CP = 1004.0
LAUNCH_LAYER_M = (1000.0, 3000.0)
LIMIT_NOT_FORCED = 0
LIMIT_CRITICAL = 1
LIMIT_TURNING = 2
LIMIT_OPEN = 3


def coriolis(lat_deg):
    """Coriolis parameter f (1/s), signed, for latitude in degrees."""
    return 2.0 * OMEGA * np.sin(np.radians(lat_deg))


def gravity(z):
    """Gravity acceleration (m/s^2) at height z above sea level."""
    return G * (EARTH_RADIUS / (EARTH_RADIUS + z)) ** 2


def buoyancy_frequency_sq(t, z, g=G, cp=CP):
    """N^2 (1/s^2) from temperature t (..., nz) on heights z (nz,), same shape as t; g a constant or a profile (nz,)."""
    return g / t * (np.gradient(t, z, axis=-1) + g / cp)


def scale_height(t):
    """Scale height H = R_d T / g (m), same shape as t."""
    return R_D * t / G


def density(p, t):
    """Density p / (R_d T) (kg/m^3), same shape as the inputs."""
    return p / (R_D * t)


def forcing_azimuth(u, v):
    """Compass azimuth (deg, 0..360) against the wind, i.e. the direction the wind comes from; shape of u."""
    return np.degrees(np.arctan2(-np.asarray(u), -np.asarray(v))) % 360.0


def along_wave_wind(u, v, azimuth_deg):
    """Wind component along the wave vector, shape (..., nz, naz); a scalar azimuth gives naz = 1."""
    az = np.radians(np.atleast_1d(azimuth_deg))
    return u[..., None] * np.sin(az) + v[..., None] * np.cos(az)


def layer_mean(field, z, z0, z1):
    """NaN-ignoring mean of field (..., nz) over the levels with z0 <= z <= z1; shape (...)."""
    return np.nanmean(field[..., (z >= z0) & (z <= z1)], axis=-1)


def inertial_limit(wavelength_h, f):
    """Inertial (Jones) limit |f| lambda_h / (2 pi) in m/s; zero for f = 0."""
    return np.abs(f) * np.asarray(wavelength_h) / (2.0 * np.pi)


def first_nonpositive(z, g, z_start, z_stop):
    """Lowest height in [z_start, z_stop) where g (..., nz, naz) is <= 0, linear crossing; inf if none."""
    g = np.moveaxis(g, -2, -1)
    mask = np.broadcast_to((z >= z_start) & (z < np.asarray(z_stop)[..., None]), g.shape)
    hit = mask & (g <= 0)
    i = hit.argmax(-1)
    i0 = np.maximum(i - 1, 0)

    def pick(a, idx):
        return np.take_along_axis(a, idx[..., None], -1)[..., 0]

    g0, g1 = pick(g, i0), pick(g, i)
    usable = (i0 != i) & pick(mask, i0) & (g0 > 0)
    frac = np.where(usable, g0 / np.where(usable, g0 - g1, 1.0), 1.0)
    z_hit = z[i0] + (z[i] - z[i0]) * frac
    return np.where(hit.any(-1), z_hit, np.inf)


def critical_level(z, u_par, u_par_launch, u_min=0.0, z_start=None):
    """Critical height (..., naz) from u_par (..., nz, naz) and launch u_par (..., naz): inf if none, nan if not forced."""
    z_start = z[0] if z_start is None else z_start
    crit = first_nonpositive(z, -u_min - u_par, z_start, np.inf)
    return np.where(u_par_launch < -u_min, crit, np.nan)


def vertical_wavenumber_sq(u_par, n2, h_scale, wavelength_h=None):
    """m^2 (..., nz, naz) from u_par (..., nz, naz), n2 and h_scale (..., nz); hydrostatic N^2/U^2 if no wavelength_h."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m2 = n2[..., None] / u_par**2
    if wavelength_h is None:
        return m2
    return m2 - (2.0 * np.pi / wavelength_h) ** 2 - 0.25 / h_scale[..., None] ** 2


def vertical_wavelength(m2):
    """Vertical wavelength 2 pi / m (m) from m^2, NaN where m^2 <= 0."""
    with np.errstate(invalid="ignore"):
        return 2.0 * np.pi / np.sqrt(np.where(m2 > 0, m2, np.nan))


def turning_level(z, m2, z_start, z_critical):
    """Lowest height (..., naz) in [z_start, z_critical) with m^2 <= 0; inf if none, nan where z_critical is nan."""
    turn = first_nonpositive(z, m2, z_start, z_critical)
    return np.where(np.isnan(z_critical), np.nan, turn)


def highest_level(z, u, v, t, azimuths_deg, wavelengths_h, lat_deg, launch_layer=LAUNCH_LAYER_M):
    """Highest height reached (..., naz, nlambda) and limit code (same shape); open pairs get z[-1]."""
    az = np.atleast_1d(azimuths_deg)
    f = coriolis(lat_deg)
    u_par = along_wave_wind(u, v, az)
    launch = along_wave_wind(layer_mean(u, z, *launch_layer), layer_mean(v, z, *launch_layer), az)
    n2, h_scale = buoyancy_frequency_sq(t, z), scale_height(t)
    reach, code = [], []
    for lam in np.atleast_1d(wavelengths_h):
        crit = critical_level(z, u_par, launch, inertial_limit(lam, f), launch_layer[1])
        m2 = vertical_wavenumber_sq(u_par, n2, h_scale, lam)
        turn = turning_level(z, m2, launch_layer[1], crit)
        top = np.minimum(crit, turn)
        reach.append(np.where(np.isinf(top), z[-1], top))
        code.append(np.select(
            [np.isnan(crit), turn < crit, np.isfinite(crit)],
            [LIMIT_NOT_FORCED, LIMIT_TURNING, LIMIT_CRITICAL], LIMIT_OPEN))
    return np.stack(reach, -1), np.stack(code, -1)


def reaching_share(z, z_reach):
    """Share (..., nz) of the pairs in z_reach (..., naz, nlambda) whose highest level is at or above each height; NaN pairs count as not reaching."""
    reach = np.where(np.isnan(z_reach), -np.inf, z_reach)
    return (reach[..., None, :, :] >= z[:, None, None]).mean(axis=(-2, -1))


def growth_potential(u_par):
    """Convective-saturation potential energy U_par^2 / 4 (J/kg), shape of u_par."""
    return u_par**2 / 4.0
