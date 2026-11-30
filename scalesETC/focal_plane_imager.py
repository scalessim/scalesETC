from scipy.ndimage import shift
import astropy.io.fits as pyfits
import matplotlib.pyplot as plt
import numpy as np
import astropy.units as u
from ipywidgets import IntProgress,Label
from IPython.display import display
from copy import deepcopy
from scipy.sparse.linalg import lsmr


class FocalPlaneImager:
    def __init__(self, args, gain=40.):

        self.gain = gain #e/DN
        self.SkyBG = args['SkyBG']
        self.SkyTrans = args['SkyTrans']
        self.Inst = args['InstTransEm']
        self.QE = args['QE']
        self.Filter = args['Filter']
        self.PSF = args['PSF']
        self.lam = args['OversampLams']

        self.area = 76. * u.m**2 ###collecting area of telescope

        self.SA_pp = (0.006*u.arcsec)**2
        
        
        self.dlam = self.lam[1]-self.lam[0] ###dlam of oversampled wavelength 


    
    def get_fp(self, dit, nexps, 
               Target=None, cube=None, shot_off=False,
               bg_off=False, verbose=False,return_phots=False,
               vortex=False, fixpsf=False, dn_bkg=0.0):
        


        skybg = self.SkyBG.resample(self.lam) * self.SA_pp        
        instbg = self.Inst.get_em(self.lam) * self.SA_pp 

        #plt.plot(self.lam,skybg)
        #plt.xlim(2.8,4.2)
        #plt.show()

        qe = self.QE.get_qe(self.lam)

        filtertrans = self.Filter.interp(self.lam)
        skytrans = self.SkyTrans.resample(self.lam)
        teltrans,insttrans = self.Inst.get_trans(self.lam)
        self.trans = teltrans*insttrans*filtertrans*skytrans

        #plt.plot(self.lam,self.trans)
        #plt.show()



        bg_spec_in_phot = dit*(teltrans*insttrans*filtertrans*skybg + insttrans*filtertrans*instbg) * self.dlam * self.area.to(u.cm**2)

        #plt.plot(self.lam,bg_spec_in_phot)
        #plt.show()

        #print(np.sum(bg_spec_in_phot))

        
        bg_spec_in_dn = bg_spec_in_phot*qe / self.gain / u.electron

        #print(np.sum(bg_spec_in_dn))


        img_seq = np.zeros([nexps,2048,2048])

        if vortex==True:
            img_seq_nc = np.zeros([nexps,2048,2048])


        for nexp in range(nexps):
            #print('initializing exposures')
            img = np.ones((1, 2048, 2048))

            lamlist_trans = self.lam.value[np.where(self.trans > 0.5*np.max(self.trans))]
            lamlist = np.linspace(np.min(lamlist_trans),np.max(lamlist_trans),10)
            #print(len(lamlist_trans),len(lamlist))
            
            #lam_cent = np.sum(self.lam.value*self.trans)/np.sum(self.trans)

            if vortex==True:
                psf_nc, psf = self.PSF.PSF_sequence_imager(lamlist, nframes=1, vortex=vortex, fixpsf=fixpsf)
                img_nc = np.ones((1, 2048, 2048))
            else:
                #print('getting PSF sequence')
                psf = self.PSF.PSF_sequence_imager(lamlist,nframes=1, vortex=vortex,fixpsf=fixpsf)
                #plt.imshow(psf[0])
                #plt.colorbar()
                #plt.show()
                #stop

            #print(self.dlam)
            #plt.plot(self.lam,bg_spec_in_dn)

            if not bg_off:
                if return_phots == True:
                    img = img * np.sum(bg_spec_in_phot.value)
                    if vortex == True:
                        img_nc = img_nc * np.sum(bg_spec_in_phot.value)
                else:
                    img = img * np.sum(bg_spec_in_dn[:, None, None])
                    if vortex == True:
                        img_nc = img_nc * np.sum(bg_spec_in_dn[:, None, None])
            else:
                #print('no bkg added')
                img[:] = 0.0

            #print(np.sum(psf[0]))
            #stop
            if Target:
                #print('setting up Target')
                source = Target.resample(self.lam)
                h = 6.621e-27*u.cm*u.cm*u.g/u.s
                c = 2.9979e10*u.cm/u.s
                lamscm = self.lam.to(u.cm)
                source2 = source.to(u.cm*u.cm*u.g/u.s/u.s/u.cm/u.cm/u.micron/u.s) * lamscm / h / c * u.ph
                source_spec_in_phot = dit*self.trans*source2 * self.dlam * self.area.to(u.cm**2)
                source_spec_in_dn = source_spec_in_phot*qe / self.gain / u.electron
                #plt.plot(self.lam,source_spec_in_dn)
                #plt.show()

                #print(np.sum(source_spec_in_dn),np.sum(bg_spec_in_dn),np.sum(source_spec_in_dn)/np.sum(bg_spec_in_dn),self.gain)


                #plt.imshow(psf[0])
                #plt.colorbar()
                #plt.show()

                #stop
                ####plot wavelengths and spectrum
                #plt.plot()

                if return_phots == True:
                    img += psf[0] * np.sum(source_spec_in_phot.value)
                    if vortex == True:
                        img_nc += psf_nc[0] * np.sum(source_spec_in_phot.value)
                else:
                    img += psf[0] * np.sum(source_spec_in_dn.si.value)
                    if vortex ==True:
                        img_nc += psf_nc[0] * np.sum(source_spec_in_dn.si.value)

                    
            if cube is not None:
                h = 6.621e-27*u.cm*u.cm*u.g/u.s
                c = 2.9979e10*u.cm/u.s
                lamscm = self.lam.to(u.cm)
                cube2 = []
                for x in range(len(cube)):
                    tmp = cube[x].to(u.cm*u.cm*u.g/u.s/u.s/u.cm/u.cm/u.micron/u.s) * lamscm[x] / h / c * u.ph
                    cube2.append(tmp)
                cube2 = np.array(cube2)
                mult_phot = dit*self.trans * self.dlam * self.area.to(u.cm**2)
                mult_dn = mult_phot * qe / self.gain / u.electron
                if return_phots == True:
                    img += (cube2 * mult_phot[:, None, None]).value
                else:
                    img += (cube2 * mult_dn[:, None, None]).si.value
                    #print('scaling cube')
                img = self.PSF.convolve(psf[0],np.sum(img,axis=0))
                

            img+=dn_bkg*dit.value
            if vortex == True:
                img_nc+=dn_bkg*dit.value
            if shot_off==False: 
                img = np.random.poisson(img)
                if vortex == True:
                    img_nc = np.random.poisson(img_nc)
                        
            img_seq[nexp] = img
            if vortex == True:
                img_seq_nc[nexp] = img_nc

        if vortex == True:
            return img_seq, img_seq_nc
        else:
            return img_seq
    