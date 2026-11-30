#from scalesETC.focal_plane import *
#from scalessim.base import *
#from scalessim.io import *
#from scalessim.detectors import *

from scalesETC.io import *
from scalesETC.focal_plane_imager import *
from scalesETC.psfs import *
from scalesETC.targs import *

from ipywidgets import IntProgress, Label
from IPython.display import display
from scipy.sparse import *
from astropy import units as u
import numpy as np


class SCALES_Imager:
    def __init__(self,scalesmode,guidestar,verbose=False,fullfr=False,
                 haka=False,hcipy=False,iwa=False,
                 ccurves=False,filt_type='total_throughput',gain=40):
        self.filtnam = scalesmode.value
        self.filt = ImagerFilter(mode=self.filtnam,fkw=filt_type)
        if filt_type=='total_throughput': self.sc_trans=[1.0]
        else: self.sc_trans=[0.4]
        self.plams = self.filt.x

        self.PSF = PSFs(self,guidestar,ccurves=ccurves,haka=haka,hcipy=hcipy,iwa=iwa)
        self.gain=gain



    def image(self,targ=None,cube=None,
             inst_emissivities = [0.4],inst_temps = [277*u.K],
             dit=1,nexps=1,vortex=False,
             vapor = 1.0, airmass = 1.0,
             shot_off=False,verbose=False,fixpsf=False,
             skytrans_off=False,bkg_off=False,dn_bkg=0):
 
        self.skybg = SkyBG(vapor,airmass)
        self.skytrans = SkyTrans(vapor,airmass)
        if skytrans_off==True: self.skytrans.y = np.ones(self.skytrans.y.shape)*u.dimensionless_unscaled
        self.atmodisp = AtmoDispersion(90,20,600)

        self.inst = InstTransEm(tel_AO_ems=inst_emissivities, temps=inst_temps, sc_trans=self.sc_trans)
        self.qe = QE()


        self.args = {
                    'SkyBG':self.skybg,
                    'SkyTrans':self.skytrans,
                    'InstTransEm':self.inst,
                    'Filter':self.filt,
                    'QE':self.qe,
                    'OversampLams':self.plams,
                    'PSF':self.PSF
                    }
            
        self.fp = FocalPlaneImager(self.args, self.gain)

        if targ!=None:
            res = self.fp.get_fp(dit*u.s,nexps,Target=targ,
                                 bg_off = bkg_off,shot_off=shot_off,
                                 verbose=verbose,vortex=vortex,fixpsf=fixpsf,dn_bkg=dn_bkg)
            if vortex == False:
                img_seq = res
            else: 
                img_seq,img_seq_nc = res


        elif cube!=None:        
            img_seq = self.fp.get_fp(dit*u.s,nexps,cube=cube,
                                     bg_off = bkg_off,shot_off=shot_off,
                                     verbose=verbose,vortex=vortex,fixpsf=fixpsf,dn_bkg=dn_bkg)
        if vortex==False:
            return img_seq
        else:
            return img_seq, img_seq_nc
        """
        targ_bg = Target(np.linspace(1.8,5.4,1000),np.zeros(1000))
        img_seq_bg,IFScube_seq_bg = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,Target=targ_bg,
                                 bg_off = bkg_off,extraction=extraction,shot_off=shot_off,
                                 verbose=verbose,medium=self.med,vortex=False)

        if bkgsub==True:
            if vortex==False:
                return img_seq-img_seq_bg, IFScube_seq-IFScube_seq_bg, self.rlams
            else:
                return img_seq-img_seq_bg, IFScube_seq-IFScube_seq_bg, img_seq_nc-img_seq_bg, IFScube_seq_nc-IFScube_seq_bg, self.rlams

        if bkgsub==False:
            if vortex==False:
                return img_seq, img_seq_bg, IFScube_seq, IFScube_seq_bg, self.rlams
            else:
                return img_seq, img_seq_bg, IFScube_seq, IFScube_seq_bg, img_seq_nc, img_seq_bg, IFScube_seq_nc, IFScube_seq_bg, self.rlams
        """


 
    def point_snr_cube(self,targ=None,cube=None,
             inst_emissivities = [0.4],inst_temps = [277*u.K],
             dit=1,nexps=1,fixpsf=True,
             vapor = 1.0, airmass = 1.0,
             verbose=False,skytrans_off=False,bkg_off=False,
             xc=None,yc=None,dn_bkg=0):

        if xc==None:
            yc=1024
            xc=1024
            
        
        self.skybg = SkyBG(vapor,airmass)
        self.skytrans = SkyTrans(vapor,airmass)
        if skytrans_off==True: self.skytrans.y = np.ones(self.skytrans.y.shape)*u.dimensionless_unscaled
        self.atmodisp = AtmoDispersion(90,20,600)

        self.inst = InstTransEm(tel_AO_ems=inst_emissivities, temps=inst_temps, sc_trans=self.sc_trans)
        self.qe = QE()


        self.args = {
                'SkyBG':self.skybg,
                'SkyTrans':self.skytrans,
                'InstTransEm':self.inst,
                'Filter':self.filt,
                'QE':self.qe,
                'OversampLams':self.plams,
                'PSF':self.PSF
                }
                    
        self.fp = FocalPlaneImager(self.args, self.gain)

        if targ!=None:
            img_seq = self.fp.get_fp(dit*u.s,nexps,Target=targ,
                        bg_off = bkg_off,shot_off=True,fixpsf=True,
                        verbose=verbose,vortex=False,dn_bkg=dn_bkg)

            targ_bg = Target(targ.x.value,np.zeros(len(targ.x)))

            img_seq_bg = self.fp.get_fp(dit*u.s,nexps,Target=targ_bg,
                                    bg_off = bkg_off,shot_off=True,fixpsf=True,
                                    verbose=verbose,vortex=False,dn_bkg=dn_bkg)
            
        
        
        elif cube!=None:        
            img_seq = self.fp.get_fp(dit*u.s,nexps,cube=cube,
                                    bg_off = bkg_off,shot_off=True,
                                    verbose=verbose,vortex=False,fixpsf=True,dn_bkg=dn_bkg)

            img_seq_bg = self.fp.get_fp(dit*u.s,nexps,cube=np.zeros(cube.shape)*u.erg/u.cm/u.cm/u.s/u.um,
                                    bg_off = bkg_off,shot_off=True,
                                    verbose=verbose,vortex=False,fixpsf=True,dn_bkg=dn_bkg)
        



        bkgsub_seq = img_seq-img_seq_bg
        SNRlist_seq = []
        SNRimg_seq = []
        for nn in range(nexps):
            snr = calc_SNR_ap_img(bkgsub_seq[nn],img_seq_bg[nn],self.filt,yc=1024,xc=1024)
            snr_img = calc_SNR_cube(bkgsub_seq[nn],img_seq_bg[nn])
            SNRlist_seq.append(snr)
            SNRimg_seq.append(snr_img)
        SNRimg_seq = np.array(SNRimg_seq)
        SNRlist_seq = np.array(SNRlist_seq)
        return SNRimg_seq, SNRlist_seq 
            