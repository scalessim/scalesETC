import astropy.io.fits as pyfits
import numpy as np
from scipy.ndimage import zoom, shift
import matplotlib.pyplot as plt

class PSFs:
    def __init__(self,scales,guidestar,ccurves=False,haka=False,hcipy=False,iwa=False):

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
                print(self.datadir,'haka = ',haka)
                all_psfs = pyfits.getdata(self.datadir+'L_OOPAO_haka_psf_120nm_40s_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                all_psfs_c = pyfits.getdata(self.datadir+'L_OOPAO_haka_coro_120nm_40s_mag'+str(Hmag_sim)+'.fits')[:,1:109,1:109]
                self.lamref=3.776
            elif iwa==True:
                self.datadir = 'data/PSFs_OOPAO_IWA/'
                print(self.datadir)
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
    
    def interp_psfs_imfilt(self, psf, lamc=3.4):
        lam_cent = np.mean(self.lamlist)
        
        tmp = zoom(psf,lam_cent/lamc*(0.02/0.006),order=1,grid_mode=False,prefilter=False)
        if len(tmp) <= 2048:
            tmp2 = np.zeros([2048,2048])
            if len(tmp)%2!=0:
                tmp2[1024-len(tmp)//2:1024+len(tmp)//2,1024-len(tmp)//2:1024+len(tmp)//2]=shift(tmp[:-1,:-1],(-0.5,-0.5),order=1)
            else:
                tmp2[1024-len(tmp)//2:1024+len(tmp)//2,1024-len(tmp)//2:1024+len(tmp)//2]=tmp
        if len(tmp)>2048:
            tmp2=tmp[len(tmp)//2-1024:1024+len(tmp)//2,len(tmp)//2-1024:1024+len(tmp)//2]
        return tmp2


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
            if med==False:
                psf_cube.append(tmp2) 
            if med==True:
                psf_cube.append(tmp2[54-9:54+9,54-9:54+8])
        return psf_cube        

    def PSF_sequence(self, nframes = 1, verbose=False, vortex=False, med=False, fixpsf=False):
        psfs = []
        psfs_c = []
        if nframes > len(self.all_psfs):
            rep = True
        else: rep = False
        randints = np.random.choice(len(self.all_psfs),nframes,replace=rep)
        if fixpsf==True: randints = np.array([0 for ii in range(nframes)])
        #sums = np.sum(np.sum(self.all_psfs[randints],axis=-1),axis=-1)
        #sums_c = np.sum(np.sum(self.all_psfs_c[randints],axis=-1),axis=-1)
        #print(sums,sums_c,sums_c/sums)
        #stop
        for x in range(nframes):
            psfs_sing = self.all_psfs[randints[x]]/np.sum(self.all_psfs[randints[x]])
            psf_cube = self.interp_psfs_wav(psfs_sing, med=med, lamc=self.lamref)
            psf_cube_sums = np.sum(np.sum(psf_cube,axis=-1),axis=-1)
            psfs.append(psf_cube/psf_cube_sums[:,None,None])
            if vortex == True:
                psfs_sing_c = self.all_psfs_c[randints[x]]/np.sum(self.all_psfs[randints[x]])
                psf_cube_c = self.interp_psfs_wav(psfs_sing_c, med=med, lamc=self.lamref)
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

    def PSF_sequence_imager(self, nframes = 1, verbose=False, vortex=False):
        psfs = []
        psfs_c = []
        if nframes > len(self.all_psfs):
            rep = True
        else: rep = False
        randints = np.random.choice(len(self.all_psfs),nframes,replace=rep)
        for x in range(nframes):
            psf_sing = self.all_psfs[randints[x]]/np.sum(self.all_psfs[randints[x]])
            psf_new = self.interp_psfs_imfilt(psf_sing,lamc=self.lamref)
            psfs.append(psf_new/np.sum(psf_new))
            if vortex == True:
                psf_sing_c = self.all_psfs_c[randints[x]]/np.sum(self.all_psfs[randints[x]])
                psf_new_c = self.interp_psfs_imfilt(psf_sing_c,lamc=self.lamref)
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

    
