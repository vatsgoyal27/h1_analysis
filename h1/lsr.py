import math, datetime
from PyAstronomy import pyasl
from astropy.coordinates import SkyCoord

def lsr_correction(l, dt):
    # Coordinates of telescope
    longitude = 73.8253
    latitude = 18.5593
    altitude = 554

    #Coords of source from galactic lon (b = 0)
    src = SkyCoord(l=l, b=0, unit="deg", frame="galactic").icrs
    obs_ra_2000, obs_dec_2000 = src.ra.deg, src.dec.deg

    jd = pyasl.jdcnv(dt)

    corr, hjd = pyasl.helcorr(longitude, latitude, altitude, obs_ra_2000, obs_dec_2000, jd, debug=True)

    #LSR corr
    v_sun = 20.5  # peculiar velocity 
    sun_ra = math.radians(270.2)
    sun_dec = math.radians(28.7)
    obs_dec = math.radians(obs_dec_2000)
    obs_ra = math.radians(obs_ra_2000)

    a = math.cos(sun_dec) * math.cos(obs_dec)
    b = (math.cos(sun_ra) * math.cos(obs_ra)) + (math.sin(sun_ra) * math.sin(obs_ra))
    c = math.sin(sun_dec) * math.sin(obs_dec)
    v_rs = v_sun * ((a * b) + c)

    v_lsr = corr + v_rs
    print("LSR correction [km/s]: ", -v_lsr)
    print("Positive value means receding (redshift) source, negative value means approaching (blueshift) source")
    return -v_lsr