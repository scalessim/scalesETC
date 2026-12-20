import astropy.io.fits as pyfits
import numpy as np
from scipy.ndimage import zoom, shift
import matplotlib.pyplot as plt

class PSFs:
    def __init__(self,scales,guidestar,ccurves=False,haka=False,hcipy=False,iwa=False,full_field=False):

        self.lamlist = scales.plams.value
        self.datadir = 'data/PSFs/'
        
        all_psfs = []
        all_psfs_c = []
        Hmag_sim = int(guidestar.value)

        if (ccurves==False and hcipy==False):
            all_psfs = pyfits.getdata(self.datadir+'L_current_psfs_120nm_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
            all_psfs_c = pyfits.getdata(self.datadir+'L_current_coros_120nm_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
            self.lamref=3.4

        if (ccurves==True and hcipy==False):
            self.datadir = 'data/PSFs_OOPAO/'
            if haka==True:
                #print(self.datadir,'haka = ',haka)
                all_psfs = pyfits.getdata(self.datadir+'L_OOPAO_haka_psf_120nm_40s_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                all_psfs_c = pyfits.getdata(self.datadir+'L_OOPAO_haka_coro_120nm_40s_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                self.lamref=3.776
            elif iwa==True:
                self.datadir = 'data/PSFs_OOPAO_IWA/'
                #print(self.datadir)
                #all_psfs = pyfits.getdata(self.datadir+'L_IWA_psf_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                #all_psfs_c = pyfits.getdata(self.datadir+'L_IWA_coro_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                all_psfs = pyfits.getdata(self.datadir+'L_OOPAO_IWA_NCPA100_Sci0_psf_150nm_40s_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                all_psfs_c = pyfits.getdata(self.datadir+'L_OOPAO_IWA_NCPA100_Sci0_coro_150nm_40s_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                self.lamref=3.776
            else:
                all_psfs = pyfits.getdata(self.datadir+'L_OOPAO_current_psf_120nm_40s_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                all_psfs_c = pyfits.getdata(self.datadir+'L_OOPAO_current_coro_120nm_40s_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                self.lamref=3.776
        if hcipy==True:
            self.datadir = 'data/PSFs_HCIpy/'
            if haka==False:
                all_psfs = pyfits.getdata(self.datadir+'L_current_psfs_120nm_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                all_psfs_c = pyfits.getdata(self.datadir+'L_current_coros_120nm_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                self.lamref=3.4
            else:
                print('loading old haka')
                all_psfs = pyfits.getdata(self.datadir+'adi_ims_haka_n_20s_mag'+str(Hmag_sim)+'_sum.fits')[:,1:109,1:109]
                all_psfs_c = pyfits.getdata(self.datadir+'adi_ims_haka_c_20s_mag'+str(Hmag_sim)+'_sum.fits')[:,1:109,1:109]
                self.lamref=3.4

        
        self.all_psfs = all_psfs
        self.all_psfs_c = all_psfs_c

        # DRP-grid mode (SCALES(..., drp=True)): also keep the full 110 x 110 libraries (optical
        # axis at pixel 55 = n//2), so PSF cubes can fill the DRP's 120 x 120 lenslet grid
        self.all_psfs_full = None
        self.all_psfs_c_full = None
        if full_field:
            fpsf, fcoro = self._psf_files(Hmag_sim, ccurves=ccurves, haka=haka, hcipy=hcipy, iwa=iwa)
            self.all_psfs_full = pyfits.getdata(fpsf)
            self.all_psfs_c_full = pyfits.getdata(fcoro)

    @staticmethod
    def _psf_files(Hmag_sim, ccurves=False, haka=False, hcipy=False, iwa=False):
        """PSF and coronagraphic PSF library files, as chosen in __init__ (the last match wins there)."""
        f = None
        if (ccurves==False and hcipy==False):
            f = ('data/PSFs/L_current_psfs_120nm_mag', 'data/PSFs/L_current_coros_120nm_mag', '.fits')
        if (ccurves==True and hcipy==False):
            if haka==True:
                f = ('data/PSFs_OOPAO/L_OOPAO_haka_psf_120nm_40s_mag', 'data/PSFs_OOPAO/L_OOPAO_haka_coro_120nm_40s_mag', '.fits')
            elif iwa==True:
                f = ('data/PSFs_OOPAO_IWA/L_OOPAO_IWA_NCPA100_Sci0_psf_150nm_40s_mag',
                     'data/PSFs_OOPAO_IWA/L_OOPAO_IWA_NCPA100_Sci0_coro_150nm_40s_mag', '.fits')
            else:
                f = ('data/PSFs_OOPAO/L_OOPAO_current_psf_120nm_40s_mag', 'data/PSFs_OOPAO/L_OOPAO_current_coro_120nm_40s_mag', '.fits')
        if hcipy==True:
            if haka==False:
                f = ('data/PSFs_HCIpy/L_current_psfs_120nm_mag', 'data/PSFs_HCIpy/L_current_coros_120nm_mag', '.fits')
            else:
                f = ('data/PSFs_HCIpy/adi_ims_haka_n_20s_mag', 'data/PSFs_HCIpy/adi_ims_haka_c_20s_mag', '_sum.fits')
        return f[0]+str(Hmag_sim)+f[2], f[1]+str(Hmag_sim)+f[2]

    def scale_psf_fourier(self, psf, lam, lam_sim, pix_in=0.02, pix_out=0.006,
                      nout1=2048, nout2=2048, center_in=None, renorm=True):
        """Resample a band-limited PSF to a new wavelength and pixel scale.

        Uses exact (sinc) interpolation via a matrix Fourier transform, so the core
        peak is not smoothed and the optical axis stays on pixel (nout1//2, nout2//2)
        at every wavelength. The output is normalized to sum 1.

        psf       : 2D input PSF (square), simulated at lam_sim with pixel scale pix_in
        lam       : output wavelength (same units as lam_sim)
        lam_sim   : wavelength the INPUT PSF was simulated at (not the band centre)
        nout1     : output size in y (rows)
        nout2     : output size in x (columns)
        center_in : input pixel holding the optical axis (default n//2)
        """
        n = psf.shape[0]
        if center_in is None:
            center_in = n // 2
        # put the optical axis at n//2, then at index 0 for the FFT
        p = np.roll(psf, (n // 2 - center_in, n // 2 - center_in), (0, 1))
        F = np.fft.fft2(np.fft.ifftshift(p))
        if n % 2 == 0:                      # drop the ambiguous Nyquist row/column (~0 for an oversampled PSF)
            F[n // 2, :] = 0
            F[:, n // 2] = 0
        f = np.fft.fftfreq(n)               # cycles per input pixel

        # output pixel k is at angle (k - nout//2)*pix_out; at lam_sim that angle is scaled by lam_sim/lam
        scale = (pix_out / pix_in) * (lam_sim / lam)
        yin = (np.arange(nout1) - nout1 // 2) * scale
        xin = (np.arange(nout2) - nout2 // 2) * scale
        Ey = np.exp(2j * np.pi * np.outer(yin, f))
        Ex = np.exp(2j * np.pi * np.outer(xin, f))
        out = (Ey @ F @ Ex.T).real / n**2

        # outside the original field there is no data; zero it to avoid periodic wrap-around
        out[np.abs(yin) > n / 2 - 1, :] = 0
        out[:, np.abs(xin) > n / 2 - 1] = 0
        out = np.clip(out, 0, None)
        if renorm == True: res = out/out.sum()
        else: res = out
        return res


    def interp_psfs_fourier(self, psf, lamlist, lam_sim=3.78, **kw):
        """Broadband PSF: average of monochromatic scaled PSFs, each normalized to sum 1."""
        out = np.zeros([kw.get('nout1', 2048), kw.get('nout2', 2048)])
        for lam in lamlist:
            out += self.scale_psf_fourier(psf, lam, lam_sim, **kw)
        return out / len(lamlist)

    def interp_psf_cube_fourier(self, psf, lamlist, lam_sim=3.78, **kw):
        """Broadband PSF: average of monochromatic scaled PSFs, each normalized to sum 1."""
        out = np.zeros([len(lamlist),kw.get('nout1', 108),kw.get('nout2', 108)])
        for l in range(len(lamlist)):
            lam = lamlist[l]
            out[l] = self.scale_psf_fourier(psf, lam, lam_sim, **kw)
        return out 
        
    def interp_psfs_imfilt(self, psf, lamlist, lamc=3.4):
        psf_out = np.zeros([2048,2048])
        for lam_cent in lamlist:
            tmp = zoom(psf,lam_cent/lamc*(0.02/0.006),order=1,grid_mode=False,prefilter=False)
            tmp = tmp/np.sum(tmp)
            if len(tmp) <= 2048:
                tmp2 = np.zeros([2048,2048])
                if len(tmp)%2!=0:
                    tmp2[1024-len(tmp)//2:1024+len(tmp)//2,1024-len(tmp)//2:1024+len(tmp)//2]=shift(tmp[:-1,:-1],(-0.5,-0.5),order=1)
                else:
                    tmp2[1024-len(tmp)//2:1024+len(tmp)//2,1024-len(tmp)//2:1024+len(tmp)//2]=tmp
            if len(tmp)>2048:
                tmp2=tmp[len(tmp)//2-1024:1024+len(tmp)//2,len(tmp)//2-1024:1024+len(tmp)//2]
            #tmp3 = tmp2/np.max(tmp2)*np.max(psf/np.sum(psf))
            f = plt.figure()
            f.add_subplot(121)
            plt.imshow((psf/np.sum(psf))**0.1)
            plt.colorbar()
            f.add_subplot(122)
            plt.imshow(tmp2**0.1)
            plt.colorbar()
            plt.show()
            #stop
            psf_out+=tmp2
        return psf_out/len(lamlist)


    def interp_psfs_wav(self, psf, lamc=3.4, med=False):
        lams_binned = self.lamlist
        psf_cube = []
        for i in range(len(lams_binned)):
            tmp = zoom(psf,lams_binned[i]/lamc,order=1,grid_mode=False,prefilter=False)
            if len(tmp) <= 108:
                tmp2 = np.zeros([108,108])
                if len(tmp)%2!=0:
                    tmp2[54-len(tmp)//2:54+len(tmp)//2,54-len(tmp)//2:54+len(tmp)//2]=shift(tmp[:-1,:-1],(-0.5,-0.5),order=1)
                else:
                    tmp2[54-len(tmp)//2:54+len(tmp)//2,54-len(tmp)//2:54+len(tmp)//2]=tmp
            if len(tmp)>108:
                tmp2=tmp[len(tmp)//2-54:54+len(tmp)//2,len(tmp)//2-54:54+len(tmp)//2]
            tmp3 = tmp2/np.max(tmp2)*np.max(psf/np.sum(psf))
            if med==False:
                psf_cube.append(tmp3) 
            if med==True:
                psf_cube.append(tmp3[54-9:54+9,54-9:54+8])
            f = plt.figure()
            f.add_subplot(121)
            plt.imshow(psf/np.sum(psf))
            plt.colorbar()
            f.add_subplot(122)
            plt.imshow(tmp3)
            plt.colorbar()
            plt.show()
            stop
        return psf_cube        

    def PSF_sequence(self, nframes = 1, verbose=False, vortex=False, med=False, fixpsf=False, nout=None):
        """nout=(ny, nx): output lenslet grid (DRP-grid mode); uses the full-field libraries if loaded.
        The optical axis is at lenslet (ny//2, nx//2)."""
        src, src_c = self.all_psfs, self.all_psfs_c
        if nout is not None and self.all_psfs_full is not None:
            src, src_c = self.all_psfs_full, self.all_psfs_c_full
        psfs = []
        psfs_c = []
        if nframes > len(self.all_psfs):
            rep = True
        else: rep = False
        randints = np.random.choice(len(self.all_psfs),nframes,replace=rep)
        if fixpsf==True: randints = np.array([0 for ii in range(nframes)])
        print(randints)
        #sums = np.sum(np.sum(self.all_psfs[randints],axis=-1),axis=-1)
        #sums_c = np.sum(np.sum(self.all_psfs_c[randints],axis=-1),axis=-1)
        #print(sums,sums_c,sums_c/sums)
        #stop
        if med==False:
            nout1=108
            nout2=108
        else:
            nout1=18
            nout2=17
        if nout is not None:
            nout1, nout2 = int(nout[0]), int(nout[1])
        for x in range(nframes):
            psfs_sing = src[randints[x]]/np.sum(src[randints[x]])
            #psf_cube = self.interp_psfs_wav(psfs_sing, med=med, lamc=self.lamref)
            #psf_cube_sums = np.sum(np.sum(psf_cube,axis=-1),axis=-1)
            #psfs.append(psf_cube/psf_cube_sums[:,None,None])
            psf_cube = self.interp_psf_cube_fourier(psfs_sing, self.lamlist, lam_sim=self.lamref, 
                                    pix_in=0.02, pix_out=0.02,nout1=nout1,nout2=nout2, renorm=False)
            psf_cube_sums = np.sum(np.sum(psf_cube,axis=-1),axis=-1)
            psfs.append(psf_cube/psf_cube_sums[:,None,None])
            #psfs.append(psf_cube)
            if vortex == True:
                psfs_sing_c = src_c[randints[x]]/np.sum(src[randints[x]])
                #psf_cube_c = self.interp_psfs_wav(psfs_sing_c, med=med, lamc=self.lamref)
                #psfs_c.append(psf_cube_c/psf_cube_sums[:,None,None])
                psf_cube_c = self.interp_psf_cube_fourier(psfs_sing_c, self.lamlist, lam_sim=self.lamref, 
                                                    pix_in=0.02, pix_out=0.02,nout1=nout1,nout2=nout2,renorm=False)
                psfs_c.append(psf_cube_c/psf_cube_sums[:,None,None])

        psfs = np.array(psfs)
        psfs_c = np.array(psfs_c)
        #print(psfs.shape)
        #sums = np.sum(np.sum(psfs[0],axis=-1),axis=-1)
        #sums_c = np.sum(np.sum(psfs_c[0],axis=-1),axis=-1)
        #print(sums,sums_c,sums_c/sums)
        #stop
        if vortex == False: return psfs
        if vortex == True: return psfs, psfs_c

    def PSF_sequence_imager_lamcent(self, lam_cent, nframes = 1, verbose=False, vortex=False):
        psfs = []
        psfs_c = []
        if nframes > len(self.all_psfs):
            rep = True
        else: rep = False
        randints = np.random.choice(len(self.all_psfs),nframes,replace=rep)
        for x in range(nframes):
            print('interpolating psf')
            psf_sing = self.all_psfs[randints[x]]/np.sum(self.all_psfs[randints[x]])
            psf_new = self.interp_psfs_imfilt(psf_sing,lam_cent,lamc=self.lamref)
            psfs.append(psf_new/np.sum(psf_new))
            if vortex == True:
                psf_sing_c = self.all_psfs_c[randints[x]]/np.sum(self.all_psfs[randints[x]])
                psf_new_c = self.interp_psfs_imfilt(psf_sing_c,lam_cent,lamc=self.lamref)
                psfs_c.append(psf_new_c/np.sum(psf_new_c))
        psfs = np.array(psfs)
        psfs_c = np.array(psfs_c)
        if vortex == False: return psfs
        if vortex == True: return psfs, psfs_c


    def PSF_sequence_imager(self, lamlist, nframes = 1, verbose=False, vortex=False, fixpsf=False):
            psfs = []
            psfs_c = []
            if nframes > len(self.all_psfs):
                rep = True
            else: rep = False
            randints = np.random.choice(len(self.all_psfs),nframes,replace=rep)
            if fixpsf==True: randints = np.array([0 for ii in range(nframes)])

            for x in range(nframes):
                #print('interpolating psf')
                psf_sing = self.all_psfs[randints[x]]/np.sum(self.all_psfs[randints[x]])
                #psf_new = self.interp_psfs_imfilt(psf_sing,lamlist,lamc=self.lamref)
                psf_new = self.interp_psfs_fourier(psf_sing, lamlist, lam_sim=self.lamref)
                psfs.append(psf_new/np.sum(psf_new))
                if vortex == True:
                    psf_sing_c = self.all_psfs_c[randints[x]]/np.sum(self.all_psfs[randints[x]])
                    #psf_new_c = self.interp_psfs_imfilt(psf_sing_c,lamlist,lamc=self.lamref)
                    psf_new_c = self.interp_psfs_fourier(psf_sing_c, lamlist, lam_sim=self.lamref)
                    psfs_c.append(psf_new_c/np.sum(psf_new_c))
            psfs = np.array(psfs)
            psfs_c = np.array(psfs_c)
            if vortex == False: return psfs
            if vortex == True: return psfs, psfs_c

    def convolve(self, psf, scene):
        print(psf.shape)
        scene_conv = np.zeros_like(psf)
        if len(psf.shape)==2:
            if len(scene.shape)==3:
                FT_psf=np.fft.fft2(psf)
                FT_scene=np.array([np.fft.fft2(scene[i]) for i in range(len(scene))])
                FT_conv=np.array([FT_psf*FT_scene[i] for i in range(len(scene))])
                #print(np.sum(scene[i]))
                #print(np.sum(psf[i]))
                for i in range(len(scene_conv)):
                    scene_conv[i] = np.array([np.real(np.fft.ifftshift(np.fft.ifft2(FT_conv[jj]))) 
                                         for jj in range(len(FT_conv))])
            if len(scene.shape)==2:
                FT_psf=np.fft.fft2(psf)
                FT_scene=np.fft.fft2(scene)
                FT_conv=FT_psf*FT_scene
                scene_conv = np.real(np.fft.ifftshift(np.fft.ifft2(FT_conv)))
        if len(psf.shape)==3:
            FT_psf=np.array([np.fft.fft2(psf[i]) for i in range(len(psf))])
            FT_scene=np.array([np.fft.fft2(scene[i]) for i in range(len(scene))])
            FT_conv=FT_psf*FT_scene
            #print(np.sum(scene[i]))
            #print(np.sum(psf[i]))
            for i in range(len(scene_conv)):
                scene_conv[i] = np.array([np.real(np.fft.ifftshift(np.fft.ifft2(FT_conv[jj]))) 
                                     for jj in range(len(FT_conv))])
                #print(np.sum(scene_conv[i]))
        if len(psf.shape)>3:
            for i in range(len(psf)):
                #sums = np.array([np.sum(psf[i][jj]) for jj in range(len(psf[i]))])
                #plt.plot(range(len(sums)),sums)
                #plt.show()
                #sums_scene = np.array([np.sum(scene[k]) for k in range(len(scene))])
                #plt.plot(range(len(sums_scene)),sums_scene)
                #plt.show()
                FT_psf = np.array([np.fft.fft2(psf[i][jj]) for jj in range(len(psf[i]))])
                FT_scene = np.array([np.fft.fft2(scene[k]) for k in range(len(scene))])
                FT_conv = FT_psf*FT_scene
                scene_conv[i] = np.array([np.real(np.fft.ifftshift(np.fft.ifft2(FT_conv[jj]))) 
                                     for jj in range(len(FT_conv))])
                #sums = [np.sum(scene_conv[i][jj]) for jj in range(len(scene_conv[i]))]
                #plt.plot(range(len(sums)),sums)
                #plt.show()                
                #stop
            

        return scene_conv

    
