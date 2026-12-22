import math, datetime
from PyAstronomy import pyasl
from astropy.coordinates import SkyCoord

def lsr_correction(l, time_ist, lon=73.8253, lat=18.5593, alt=554):
    """Returns km/s to ADD to the observed velocity."""
    src = SkyCoord(l=l, b=0, unit="deg", frame="galactic").icrs
    ra, dec = src.ra.deg, src.dec.deg

    utc = time_ist - datetime.timedelta(hours=5, minutes=30)
    corr, _ = pyasl.helcorr(lon, lat, alt, ra, dec, pyasl.jdcnv(utc))

    # Sun's motion towards the solar apex
    sun_ra, sun_dec = math.radians(270.2), math.radians(28.7)
    ra, dec = math.radians(ra), math.radians(dec)
    v_sun = 20.5 * (math.cos(sun_dec)*math.cos(dec)*math.cos(sun_ra - ra)
                    + math.sin(sun_dec)*math.sin(dec))
    return corr + v_sun