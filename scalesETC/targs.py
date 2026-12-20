from astropy import units as u
import numpy as np
import astropy.io.fits as pyfits
from .io import *
import astropy.constants as const
import astropy.units as u
from scipy import ndimage

def phoenix_star(T_s = 3800,logg = 4.5,zz = 0.0,rstar = 1.0,dstar = 20,
                 Hmag = None, Lmag=None, Kmag=None, Mmag=None,
                 phoenixdir='data/PHOENIX_HiRes/'):
    """
    inputs:
        T_s - effectve temperature in K
        logg - log surface gravity in cgs
        zz - metallicity
        rstar - stellar radius in R_sun
        dstar - distance to the system in pc

    returns:
        wav - list of wavelengths in microns
        fluxs - specific intensity in erg/s/cm^2/micron
    """
    logg = '%.2f' % logg
    if T_s < 10000: T_s = '0'+str(int(T_s))

    #specstar = pyfits.getdata('PHOENIX_HiRes/lte'+str(T_s)+'-'+str(logg)+'-'+str(zz)+'.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits') #flux units are erg/s/cm^2/cm
    specstar = pyfits.getdata(phoenixdir+'lte'+str(T_s)+'-'+str(logg)+'-'+str(zz)+'.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits') #flux units are erg/s/cm^2/cm
    wav = pyfits.getdata(phoenixdir+'/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits') #units are angstrom
    wav = wav / 1.0e4 ##now units are um
    rstar = rstar*u.R_sun.to(u.cm) 
    dstar = dstar*u.pc.to(u.cm)
    I_lam = specstar * (rstar / dstar)**2 * 1.0e-4 ##to convert from /cm to /um
    
    Lflux = np.mean(I_lam[np.where(np.abs(wav-3.4)<0.45)])
    Kflux = np.mean(I_lam[np.where(np.abs(wav-2.19)<0.27)])
    Mflux = np.mean(I_lam[np.where(np.abs(wav-5.03)<0.53)])
    Hflux = np.mean(I_lam[np.where(np.abs(wav-1.63)<0.2)])

    Lmag_t = -2.5*np.log10(Lflux/(Jy_to_flam(288.0,3.4)))
    Mmag_t = -2.5*np.log10(Mflux/(Jy_to_flam(158.0,5.03)))
    Kmag_t = -2.5*np.log10(Kflux/(Jy_to_flam(653.0,2.19)))
    Hmag_t = -2.5*np.log10(Hflux/(Jy_to_flam(1040.0,1.63)))

    targ = Target(wav,I_lam)
    
    if Lmag!=None:
        targ = Target(wav,I_lam*(10**(-(Lmag-Lmag_t)/2.5)))

    if Mmag!=None:
        targ = Target(wav,I_lam*(10**(-(Mmag-Mmag_t)/2.5)))
    
    if Kmag!=None:
        targ = Target(wav,I_lam*(10**(-(Kmag-Kmag_t)/2.5)))

    if Hmag!=None:
        targ = Target(wav,I_lam*(10**(-(Hmag-Hmag_t)/2.5)))
    return targ

def sonora_planet(T_p=300,sg=100,rp=1.0,d=10.0,
                  Hmag=None, Kmag=None, Lmag=None, Mmag=None,
                  sonoradir = 'data/sonora_2018/'):
    rjup_cm = 6.9911e9
    rplan_cm = rp*rjup_cm
    pc_cm = 3.086e18
    a = np.loadtxt(sonoradir+'spectra/sp_t'+str(int(T_p))+'g'+str(sg)+'nc_m0.0.gz',skiprows=2) 
    #microns, fnu in cgs through surface (erg / s /cm^2 / Hz), lam in microns
    a = a[::-1]
    a_lo = a[np.where(a[:,0] > 0.8)]
    a_sub = a_lo[np.where(a_lo[:,0] < 5.6)]
    lplan_um = a_sub[:,0]
    
    a_dist = a_sub.copy()
    a_dist[:,1] = (rplan_cm / (d*pc_cm))**2 * a_dist[:,1] * np.pi
    
    ###convert fnu to flambda
    C = 2.998e10 ###cgs speed of light
    flam_tmp = a_dist[:,1] * C / (a_dist[:,0]*1.0e-4)**2 ###now in erg / s / cm^2 / cm
    I_lam = flam_tmp * 1.0e-4 ###now in erg / s / cm^2 / um
    wav = a_dist[:,0]

    

    Lflux = np.mean(I_lam[np.where(np.abs(wav-3.4)<0.45)])
    Kflux = np.mean(I_lam[np.where(np.abs(wav-2.19)<0.27)])
    Mflux = np.mean(I_lam[np.where(np.abs(wav-5.03)<0.53)])
    Hflux = np.mean(I_lam[np.where(np.abs(wav-1.63)<0.2)])

    Lmag_t = -2.5*np.log10(Lflux/(Jy_to_flam(288.0,3.4)))
    Mmag_t = -2.5*np.log10(Mflux/(Jy_to_flam(158.0,5.03)))
    Kmag_t = -2.5*np.log10(Kflux/(Jy_to_flam(653.0,2.19)))
    Hmag_t = -2.5*np.log10(Hflux/(Jy_to_flam(1040.0,1.63)))


    targ = Target(wav,I_lam)

    
    if Lmag!=None:
        targ = Target(wav,I_lam*(10**(-(Lmag-Lmag_t)/2.5)))

    if Mmag!=None:
        targ = Target(wav,I_lam*(10**(-(Mmag-Mmag_t)/2.5)))

    if Kmag!=None:
        targ = Target(wav,I_lam*(10**(-(Kmag-Kmag_t)/2.5)))

    if Hmag!=None:
        targ = Target(wav,I_lam*(10**(-(Hmag-Hmag_t)/2.5)))
    
    return targ


def planet_and_bkg(T_p=300,sg=100,rp=1.0,d=10.0,Lmag=None,Mmag=None,Kmag=None):
    target = sonora_planet(T_p=T_p,sg=sg,rp=rp,d=d,Kmag=Kmag,Lmag=Lmag,Mmag=Mmag)        
    wav = target.x
    targ_bg = Target(wav,np.zeros(wav.shape))
    return target, targ_bg


def star_and_bkg(T_s=3800,logg=4.5,zz=0.0,rstar=1.0,dstar=20,
                 Kmag=None,Lmag=None,Mmag=None):
    target = phoenix_star(T_s=T_s,logg=logg,zz=zz,rstar=rstar,dstar=dstar,Kmag=Kmag,Lmag=Lmag,Mmag=Mmag)
    targ_bg = Target(wav,np.zeros(wav.shape))
    return targ, targ_bg


def rotate(origin, point, angle):
    """
    Rotate a point counterclockwise by a given angle around a given origin.

    The angle should be given in radians.
    """
    ox, oy = origin
    px, py = point
    angle1 = np.deg2rad(angle)
    qx = ox + np.cos(angle1) * (px - ox) - np.sin(angle1) * (py - oy)
    qy = oy + np.sin(angle1) * (px - ox) + np.cos(angle1) * (py - oy)
    return qy, qx


def ADI_scene_targs_lowres(psf_seq,star,lams,
                            planet=None,
                            PAlist=np.linspace(-45,45,90),p_sep=350.0, p_PA=45.0,
                            psf_seq_c=[], ngrid=108):
    # ngrid: lenslets on a side (108 original ETC grid, 120 for the DRP grid, SCALES(..., drp=True));
    # the star sits on the centre lenslet ngrid//2 and the sky orientation is unchanged
    nc = ngrid//2

    star_new = star.resample(lams)

    if planet!=None:
        planet_new = planet.resample(lams)
        seps=np.array([p_sep/20.0])
        position_angles=np.deg2rad([p_PA])
        posns = np.array([nc+seps*np.cos(-position_angles), nc+seps*np.sin(-position_angles)]).T
        coords = rotate((nc,nc),posns[0],PAlist)

    scene = np.zeros([len(PAlist),len(star_new), ngrid, ngrid])
    scene_conv = np.zeros(scene.shape)

    if len(psf_seq_c)==0:
        for i in range(len(scene)):
            if planet!= None: 
                #scene[i,:,int(coords[1][i]),int(coords[0][i])] = planet_new
                imtmp = np.zeros(scene[i].shape)
                imtmp[:,nc,nc] = planet_new
                sc_planet = ndimage.shift(imtmp,(0,coords[1][i]-nc,coords[0][i]-nc),order=1)
                scene[i]+=sc_planet
            imtmp = np.zeros(scene[i].shape)
            imtmp[:,nc,nc] = star_new
            sc_star = ndimage.shift(imtmp,(0,0,0),order=1)
            scene[i] += sc_star
            for j in range(len(scene[i])):
                FTPSF = np.fft.fft2(np.fft.fftshift(psf_seq[i,j]))
                FTSCENE = np.fft.fft2(np.fft.fftshift(scene[i,j]))
                FTCONV = FTPSF*FTSCENE
                convim = np.fft.ifftshift(np.fft.ifft2(FTCONV))
                scene_conv[i][j] = np.real(convim)
        scene_conv = np.array(scene_conv)*u.erg/u.cm/u.cm/u.s/u.um
        return scene, scene_conv
    else:
        scene_conv_s = np.zeros(scene.shape)
        for i in range(len(scene)):
            imtmp = np.zeros(scene[i].shape)
            imtmp[:,nc,nc] = star_new
            sc_star = ndimage.shift(imtmp,(0,0,0),order=1)
            if planet!=None:
                imtmp = np.zeros(scene[i].shape)
                imtmp[:,nc,nc] = planet_new
                sc_planet = ndimage.shift(imtmp,(0,coords[1][i]-nc,coords[0][i]-nc),order=1)
            for j in range(len(scene[i])):
                FTPSF = np.fft.fft2(np.fft.fftshift(psf_seq[i,j]))
                FTPSF_C = np.fft.fft2(np.fft.fftshift(psf_seq_c[i,j]))
                FTSCENE_S = np.fft.fft2(np.fft.fftshift(sc_star[j]))
                FTSCENE_P = np.fft.fft2(np.fft.fftshift(sc_planet[j]))
                FTCONV_S = FTSCENE_S * FTPSF_C
                FTCONV_P = FTSCENE_P * FTPSF
                convim_s = np.fft.ifftshift(np.fft.ifft2(FTCONV_S))
                convim_p = np.fft.ifftshift(np.fft.ifft2(FTCONV_P))
                scene_conv[i][j] = np.real(convim_s + convim_p)

                convim_sn = np.fft.ifftshift(np.fft.ifft2(FTPSF*FTSCENE_S))
                scene_conv_s[i][j] = np.real(convim_sn)
            scene[i] = sc_star+sc_planet

        scene_conv = np.array(scene_conv)*u.erg/u.cm/u.cm/u.s/u.um
        scene_conv_s = np.array(scene_conv_s)*u.erg/u.cm/u.cm/u.s/u.um
        return scene, scene_conv, scene_conv_s


def ADI_scene_targs_medres(psf_seq,star,lams,
                            planet=None,
                            PAlist=np.linspace(-45,45,90),p_sep=350.0, p_PA=45.0,
                            psf_seq_c=[]):

    star_new = star.resample(lams)

    if planet!=None:
        planet_new = planet.resample(lams)
        seps=np.array([p_sep/20.0])
        position_angles=np.deg2rad([p_PA])
        posns = np.array([8+seps*np.cos(-position_angles), 9+seps*np.sin(-position_angles)]).T
        coords = rotate((8,9),posns[0],PAlist)

    scene = np.zeros([len(PAlist),len(star_new), 17, 18])
    scene_conv = np.zeros(scene.shape)

    if len(psf_seq_c)==0:
        scene_conv_s = np.zeros(scene.shape)
        for i in range(len(scene)):
            imtmp = np.zeros(scene[i].shape)
            imtmp[:,8,9] = star_new
            #sc_star = ndimage.shift(imtmp,(0,0,0),order=1)
            sc_star = imtmp
            if planet!=None:
                imtmp = np.zeros(scene[i].shape)
                imtmp[:,8,9] = planet_new
                sc_planet_shift = ndimage.shift(imtmp,(0,coords[1][i]-8,coords[0][i]-9),order=1,mode='constant',cval=0)
                sc_planet_noshift = imtmp
            for j in range(len(scene[i])):
                FTPSF = np.fft.fft2(np.fft.fftshift(psf_seq[i,j]))
                FTPSF_C = np.fft.fft2(np.fft.fftshift(psf_seq[i,j]))
                FTSCENE_S = np.fft.fft2(np.fft.fftshift(sc_star[j]))
                FTSCENE_P = np.fft.fft2(np.fft.fftshift(sc_planet[j]))
                FTCONV_S = FTSCENE_S * FTPSF_C
                FTCONV_P = FTSCENE_P * FTPSF
                convim_s = np.real(np.fft.ifftshift(np.fft.ifft2(FTCONV_S)))
                convim_p = np.real(np.fft.ifftshift(np.fft.ifft2(FTCONV_P)))
                convim_p_shift = ndimage.shift(convim_p,(0,coords[1][i]-8,coords[0][i]-9),order=1,mode='constant',cval=0)
                scene_conv[i][j] = convim_s + convim_p_shift
                convim_sn = np.fft.ifftshift(np.fft.ifft2(FTPSF*FTSCENE_S))
                scene_conv_s[i][j] = np.real(convim_sn)
            scene[i] = sc_star+sc_planet_shift

        scene_conv = np.array(scene_conv)*u.erg/u.cm/u.cm/u.s/u.um
        scene_conv_s = np.array(scene_conv_s)*u.erg/u.cm/u.cm/u.s/u.um
        return scene, scene_conv, scene_conv_s
    else:
        scene_conv_s = np.zeros(scene.shape)
        for i in range(len(scene)):
            imtmp = np.zeros(scene[i].shape)
            imtmp[:,8,9] = star_new
            #sc_star = ndimage.shift(imtmp,(0,0,0),order=1)
            sc_star = imtmp
            if planet!=None:
                imtmp = np.zeros(scene[i].shape)
                imtmp[:,8,9] = planet_new
                sc_planet_shift = ndimage.shift(imtmp,(0,coords[1][i]-8,coords[0][i]-9),order=1,mode='constant',cval=0)
                sc_planet_noshift = imtmp
            for j in range(len(scene[i])):
                FTPSF = np.fft.fft2(np.fft.fftshift(psf_seq[i,j]))
                FTPSF_C = np.fft.fft2(np.fft.fftshift(psf_seq_c[i,j]))
                FTSCENE_S = np.fft.fft2(np.fft.fftshift(sc_star[j]))
                FTSCENE_P = np.fft.fft2(np.fft.fftshift(sc_planet_noshift[j]))
                FTCONV_S = FTSCENE_S * FTPSF_C
                FTCONV_P = FTSCENE_P * FTPSF
                convim_s = np.real(np.fft.ifftshift(np.fft.ifft2(FTCONV_S)))
                convim_p = np.real(np.fft.ifftshift(np.fft.ifft2(FTCONV_P)))
                convim_p_shift = ndimage.shift(convim_p,(coords[1][i]-8,coords[0][i]-9),order=1,mode='constant',cval=0)
                scene_conv[i][j] = convim_s + convim_p_shift
                convim_sn = np.fft.ifftshift(np.fft.ifft2(FTPSF*FTSCENE_S))
                scene_conv_s[i][j] = np.real(convim_sn)
            scene[i] = sc_star+sc_planet_shift

        scene_conv = np.array(scene_conv)*u.erg/u.cm/u.cm/u.s/u.um
        scene_conv_s = np.array(scene_conv_s)*u.erg/u.cm/u.cm/u.s/u.um
        return scene, scene_conv, scene_conv_s

def Jy_to_flam(flux_Jy,lam_um):
    fnu_cgs = flux_Jy*1.0e-23
    c_cgs = const.c.to('cm/s').value
    lams_cgs = lam_um/1.0e4
    flam_cgs = fnu_cgs*c_cgs/(lams_cgs)**2
    flam_um = flam_cgs/1.0e4
    return flam_um

def flat_mJy_target(flux_mJy):
    #spec_in is input spectrum in mJy
    #lamsin is input wavelength in microns

    lamsin = np.linspace(0.9,5.5,5000)
    spec_in = np.ones(lamsin.shape)*flux_mJy
    fnu_cgs = spec_in*1.0e-26 #now in erg/s/cm^2/Hz
    c_cgs = const.c.to('cm/s').value
    lams_cgs = lamsin/1.0e4
    flam_cgs = fnu_cgs*c_cgs/(lams_cgs)**2
    flam_um = flam_cgs/1.0e4
    targ = Target(lamsin,flam_um)
    targ_bg = Target(lamsin,np.zeros(flam_um.shape))
    return targ, targ_bg

def flat_Lmag_target(Lmag):
    #spec_in is input spectrum in mJy
    #lamsin is input wavelength in microns

    lamsin = np.linspace(1.7,5.5,3000)
    flux_mJy = 10.**(-Lmag/2.5)*288.*1000.
    spec_in = np.ones(lamsin.shape)*flux_mJy
    fnu_cgs = spec_in*1.0e-26 #now in erg/s/cm^2/Hz
    c_cgs = const.c.to('cm/s').value
    lams_cgs = lamsin/1.0e4
    flam_cgs = fnu_cgs*c_cgs/(lams_cgs)**2
    flam_um = flam_cgs/1.0e4
    targ = Target(lamsin,flam_um)
    targ_bg = Target(lamsin,np.zeros(flam_um.shape))
    return targ, targ_bg

def calc_SNR_cube(signal_cube,bkg_cube):
    snrcube = signal_cube/np.sqrt(signal_cube+bkg_cube)
    return snrcube

def calc_SNR_lam_ap(signal_cube,bkg_cube,rlams,yc=54,xc=54,ny=108,nx=108):
    xs = np.linspace(0,nx-1,nx)
    ys = np.linspace(0,ny-1,ny)
    dists = np.array([[np.sqrt((x-xc)**2+(y-yc)**2) for x in xs] for y in ys])
    snrs = []
    for ll in range(len(rlams)):
        lam = rlams[ll].value
        fwhm = lam*1.0e-6/10.0*206265./0.02
        toex = np.where(dists < fwhm)
        sig = np.sum(signal_cube[ll][toex])
        noise = np.sqrt(sig + np.sum(bkg_cube[ll][toex]))
        snrs.append(sig/noise)
    return np.array(snrs)

def calc_SNR_ap_img(signal_im,bkg_im,filt,yc=1024,xc=1024):
    xs = np.linspace(0,2047,2048)
    ys = np.linspace(0,2047,2048)
    dists = np.array([[np.sqrt((x-xc)**2+(y-yc)**2) for x in xs] for y in ys])
    lam = np.sum(filt.x.value*filt.y.value)/np.sum(filt.y.value)
    fwhm = lam*1.0e-6/10.0*206265./0.006
    toex = np.where(dists < fwhm)
    sig = np.sum(signal_im[toex])
    noise = np.sqrt(sig + np.sum(bkg_im[toex]))
    snr=sig/noise
    return snr


def calc_SNR_lam_ap_med(signal_cube,bkg_cube,rlams,yc=9,xc=8,ny=18,nx=17):
    # DRP grid (SCALES(..., drp=True)): ny=17, nx=18, centre yc=8, xc=9
    xs = np.linspace(0,nx-1,nx)
    ys = np.linspace(0,ny-1,ny)
    dists = np.array([[np.sqrt((x-xc)**2+(y-yc)**2) for x in xs] for y in ys])
    #plt.imshow(dists)
    #plt.scatter(8,9)
    #plt.show()
    #stop
    snrs = []
    for ll in range(len(rlams)):
        lam = rlams[ll].value
        fwhm = lam*1.0e-6/10.0*206265./0.02
        toex = np.where(dists < fwhm*1.22)
        sig = np.sum(signal_cube[ll][toex])
        noise = np.sqrt(sig + np.sum(bkg_cube[ll][toex]))
        snrs.append(sig/noise)
    return np.array(snrs)