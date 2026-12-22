#from scalesETC.focal_plane import *
#from scalessim.base import *
#from scalessim.io import *
#from scalessim.detectors import *

from scalesETC.io import *
from scalesETC.focal_plane import *
from scalesETC.psfs import *
from scalesETC.targs import *

from ipywidgets import IntProgress, Label
from IPython.display import display
from scipy.sparse import *
from astropy import units as u
import numpy as np


def bin_rect_channels(rmat, c2rmat, rlams, nbin=2):
    """Merge each nbin adjacent channels of the original-grid rectmats into one.
    rmat: aperture rectmat (N_chan*N_spax, N_det), 0/1 boxes -> union of the merged boxes.
    c2rmat: C2 profiles (N_det, N_chan*N_spax), unit-sum columns (the projection matrix averaged
    over each channel's samples) -> mean of the merged profiles, i.e. the projection averaged
    over the merged channel's samples (still unit-sum). rlams -> mean of the merged centres.
    Cube voxels are ordered channel-major (chan, y, x), as in the reshapes in focal_plane."""
    nch = len(rlams)
    if nch % nbin:
        raise ValueError(f'{nch} channels cannot be merged in groups of {nbin}')
    nspax = rmat.shape[0] // nch
    if nspax * nch != rmat.shape[0]:
        raise ValueError(f'rectmat {rmat.shape} does not hold {nch} channels')
    pair = kron(identity(nch // nbin, format='csr'), np.ones((1, nbin)), format='csr')   # (nch/nbin, nch)
    B = kron(pair, identity(nspax, format='csr'), format='csr')                         # voxel binning
    rnew = (B @ rmat.tocsr()).tocsr()
    rnew.eliminate_zeros()
    rnew.data[:] = 1.0
    cnew = None
    if c2rmat is not None:
        cnew = (c2rmat.tocsr() @ B.T).tocsr() / nbin
    lnew = rlams.reshape(-1, nbin).mean(axis=1)
    return rnew, cnew, lnew


def drp_mode_label(rkey):
    """Folder label of a mode: 'Low-Res_L' -> 'LowResL', 'Med-Res_K' -> 'MedResK'."""
    return rkey.replace('-', '').replace('_', '')


DRP_MAT_FILES = ('{k}.npz', '{k}_lams.txt', '{k}_rect_opt.npz', '{k}_rect_lams.txt')   # + optional {k}_rect_c2.npz


def find_drp_mats(drp_dir, rkey, nchan=None):
    """Folder of a mode's DRP-grid matrices: drp_dir/<label>-nchan<N>/ (e.g.
    data/drp_mats/LowResL-nchan27/), holding {rkey}.npz and {rkey}_lams.txt (projection),
    {rkey}_rect_opt.npz, {rkey}_rect_lams.txt and optionally {rkey}_rect_c2.npz (extraction).
    nchan=None picks the mode's only set and is an error if there are several.
    Returns (folder path ending in '/', nchan)."""
    label = drp_mode_label(rkey)
    root = os.path.join(drp_dir, '')
    avail = {}
    if os.path.isdir(root):
        for name in os.listdir(root):
            pre, sep, n = name.partition('-nchan')
            if pre == label and sep and n.isdigit() and os.path.isdir(root + name):
                avail[int(n)] = root + name + '/'
    have = ', '.join(str(n) for n in sorted(avail)) or 'none'
    if not avail:
        raise FileNotFoundError(f'drp=True: no DRP-grid matrices for {rkey} in {os.path.abspath(root)} '
                                f'(expected a folder named {label}-nchan<N>)')
    if nchan is None:
        if len(avail) != 1:
            raise ValueError(f'drp=True: {rkey} has DRP-grid matrices for nchan = {have} in '
                             f'{os.path.abspath(root)}; pass nchan= to choose one')
        nchan = next(iter(avail))
    if nchan not in avail:
        raise FileNotFoundError(f'drp=True: no {label}-nchan{nchan} folder in {os.path.abspath(root)} '
                                f'(available for {rkey}: nchan = {have})')
    d = avail[nchan]
    missing = [f.format(k=rkey) for f in DRP_MAT_FILES if not os.path.isfile(d + f.format(k=rkey))]
    if missing:
        raise FileNotFoundError(f"drp=True: {os.path.abspath(d)} is missing {', '.join(missing)}")
    return d, nchan


class SCALES:
    def __init__(self,scalesmode,guidestar,gain=40.,verbose=False,fullfr=False,ccurves=False,
                 haka=False,hcipy=False,iwa=False,filt_type='asahi',
                 drp=False,drp_dir='data/drp_mats/',read_noise_dn=0.0,spaxel_scale=0.02,
                 nchan=None):
        """drp=True: DRP-grid mode. Uses the projection matrix and DRP rectmats in
        drp_dir/<mode>-nchan<nchan>/ ({rkey}.npz + {rkey}_lams.txt, {rkey}_rect_opt.npz,
        {rkey}_rect_c2.npz, {rkey}_rect_lams.txt, written by sim_oversampled_rectmat.py --etc; see
        find_drp_mats), so scenes and PSFs are on the DRP lenslet grid
        (LowRes 120 x 120, MedRes 17 x 18, optical axis at lenslet (ny//2, nx//2)), cubes are
        extracted as the DRP does ('horne' or 'chi2_lenslet') with the DRP's channels,
        and the background per spaxel uses spaxel_scale (arcsec)**2. read_noise_dn enters only the
        extraction weights. drp=False (default) keeps the original ETC behaviour.

        extraction= in image_and_cube / point_snr_cube: 'horne' (optimal extraction; the default
        on both grids), 'aperture' (original grid only: aperture sum), 'chi2'
        (original grid: unweighted whole-detector fit) or 'chi2_lenslet' (per-lenslet weighted
        fit, as the DRP). extraction='optimal' raises an error: use 'aperture' or 'horne'.

        nchan: number of extracted channels.
        Original grid (drp=False): None (default) = the full rectmat sampling (Low-Res 54, Med-Res
        1900); half of it (Low-Res 27, Med-Res 950) merges each pair of adjacent channels (see
        bin_rect_channels).
        DRP grid (drp=True): selects the matrix set in drp_dir/<mode>-nchan<nchan>/, e.g.
        data/drp_mats/LowResL-nchan27/ (see find_drp_mats). None = the mode's only set; if the
        mode has several, nchan must be given."""
        self.res = scalesmode.value.split(' ')[0]
        self.mode = scalesmode.value.split(' ')[1].split(':')[0]
        if self.res=='Med-Res': self.med=True
        else: self.med=False
        self.drp = drp

        rkey=scalesmode.value.split(' ')[0]+'_'+scalesmode.value.split(' ')[1][:-1]
        if not drp:
            pmat_file = 'data/projmats/'+rkey+'.npz'
            self.pmat = load_npz(pmat_file)
            self.plams = np.loadtxt('data/projmats/'+rkey+'_lams.txt')*u.micron

        self.wav_min = float(scalesmode.value.split(':')[1].split('-')[0])
        self.wav_max = float(scalesmode.value.split(':')[1].split('-')[1])


        if not drp:
            rmat_file = 'data/rectmats/'+rkey+'_ones.npz'
            c2rmat_file = 'data/rectmats/'+rkey+'_c2.npz'
            rlams_file = 'data/rectmats/'+rkey+'_lams.txt'

            self.rmat = load_npz(rmat_file)
            if os.path.isfile(c2rmat_file)==False:
                self.c2rmat = None
            else:
                self.c2rmat = load_npz(c2rmat_file)
            self.rlams = np.loadtxt(rlams_file)*u.micron

            nfull = len(self.rlams)
            if nchan is not None and nchan != nfull:
                if nchan * 2 != nfull:
                    raise ValueError(f'{rkey}: nchan must be {nfull} or {nfull//2}, got {nchan}')
                rm, c2, rl = bin_rect_channels(self.rmat, self.c2rmat, self.rlams.value, 2)
                self.rmat, self.c2rmat, self.rlams = rm, c2, rl*u.micron

        self.drp_args = {}
        if drp:
            from scalesETC.drp_extract import load_cube_shape
            d, self.drp_nchan = find_drp_mats(drp_dir, rkey, nchan)
            self.drp_mat_dir = d
            self.pmat = load_npz(d+rkey+'.npz').tocsr()
            self.pshape = load_cube_shape(d+rkey+'.npz')
            if self.pmat.shape[0] != 2048*2048:          # ETC orientation: (N_det, N_cube)
                self.pmat = self.pmat.T.tocsr()
            self.plams = np.loadtxt(d+rkey+'_lams.txt')*u.micron
            self.rmat = load_npz(d+rkey+'_rect_opt.npz').tocsr()
            if self.rmat.shape[1] != 2048*2048:          # OPT: (N_cube, N_det)
                self.rmat = self.rmat.T.tocsr()
            self.rshape = load_cube_shape(d+rkey+'_rect_opt.npz')
            c2rmat_file = d+rkey+'_rect_c2.npz'
            self.c2rmat = None
            if os.path.isfile(c2rmat_file):
                self.c2rmat = load_npz(c2rmat_file).tocsc()
                if self.c2rmat.shape[0] != 2048*2048:    # C2: (N_det, N_cube)
                    self.c2rmat = self.c2rmat.T.tocsc()
            self.rlams = np.loadtxt(d+rkey+'_rect_lams.txt')*u.micron
            if self.pshape is None or self.rshape is None:
                raise ValueError(f'{drp_dir}: matrices for {rkey} carry no cube_shape')
            if self.pmat.shape[1] != np.prod(self.pshape) or len(self.plams) != self.pshape[0]:
                raise ValueError(f'{rkey}: projection matrix {self.pmat.shape}, cube shape {self.pshape}, {len(self.plams)} wavelengths')
            if self.rmat.shape[0] != np.prod(self.rshape) or len(self.rlams) != self.rshape[0]:
                raise ValueError(f'{rkey}: rectmat {self.rmat.shape}, cube shape {self.rshape}, {len(self.rlams)} wavelengths')
            if self.rshape[0] != self.drp_nchan:
                raise ValueError(f'{d}: folder is labelled nchan{self.drp_nchan} but its rectmat has '
                                 f'{self.rshape[0]} channels')
            if tuple(self.pshape[1:]) != tuple(self.rshape[1:]):
                raise ValueError(f'{rkey}: projection grid {self.pshape[1:]} != rectmat grid {self.rshape[1:]}')
            self.grid = tuple(self.pshape[1:])
            self.drp_args = {'DRPGrid': True, 'ProjShape': self.pshape, 'RectShape': self.rshape,
                             'SpaxelScale': spaxel_scale*u.arcsec, 'ReadNoiseDN': read_noise_dn}

        # read noise for the extraction weights ('horne' / 'chi2_lenslet', and DRP-grid mode)
        self.drp_args.setdefault('ReadNoiseDN', read_noise_dn)
        
        print(rkey)
        self.filt = Filter(lmin=self.wav_min,lmax=self.wav_max,mode=rkey,fkw=filt_type)
        if filt_type=='total_throughput': self.sc_trans=[1.0]
        else: self.sc_trans=[0.4]
        self.PSF = PSFs(self,guidestar,ccurves=ccurves,haka=haka,hcipy=hcipy,iwa=iwa,full_field=drp)
        self.gain = gain

    def _bg_kw(self):
        """Extract background frames with the target frame's weights (per exposure), when the
        extraction uses weights ('horne' / 'chi2_lenslet', or DRP-grid mode)."""
        return {'var_image': self.fp.drp_vars} if getattr(self.fp, 'drp_vars', None) else {}

    def _grid_kw(self):
        """DRP-grid mode: lenslet grid (ny, nx) for the SNR aperture functions in targs."""
        return {'ny': self.grid[0], 'nx': self.grid[1]} if self.drp else {}



    def image_and_cube(self,targ=None,cube=None,
             inst_emissivities = [0.4],inst_temps = [277*u.K],
             dit=1,nexps=1,vortex=False,extraction=None,
             vapor = 1.0, airmass = 1.0, change_psfs=False,
             shot_off=False,verbose=False,
             skytrans_off=False,bkg_off=False,bkgsub=True,
             bkgsub_shot=False,skip_conv=False,dn_bkg=0,bgscale=1):
 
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
                    'ProjMat':self.pmat,
                    'ProjLams':self.plams,
                    'RectMat':self.rmat,
                    'C2RectMat':self.c2rmat,
                    'RectLams':self.rlams,
                    'ResMode':self.res,
                    'PSF':self.PSF
                    }
            
        self.args.update(self.drp_args)
        self.fp = FocalPlane(self.args, self.gain)

        if targ!=None:
            res = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,Target=targ,
                                 bg_off = bkg_off,extraction=extraction,shot_off=shot_off,
                                 verbose=verbose,medium=self.med,vortex=vortex,dn_bkg=dn_bkg,
                                 skip_conv=skip_conv,bgscale=bgscale)
            if vortex == False:
                img_seq,IFScube_seq = res
            else: 
                img_seq,img_seq_nc,IFScube_seq,IFScube_seq_nc = res


        elif cube!=None:        
            img_seq,IFScube_seq = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,cube=cube,
                                                 bg_off = bkg_off,extraction=extraction,shot_off=shot_off,
                                                 verbose=verbose,medium=self.med,vortex=vortex,dn_bkg=dn_bkg,
                                                 skip_conv=skip_conv,bgscale=bgscale)

        

        targ_bg = Target(np.linspace(1.8,5.4,1000),np.zeros(1000))
        if bkgsub_shot==False:
            img_seq_bg,IFScube_seq_bg = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,Target=targ_bg,
                                 bg_off = bkg_off,extraction=extraction,shot_off=True,
                                 verbose=verbose,medium=self.med,vortex=False,dn_bkg=dn_bkg,bgscale=bgscale,**self._bg_kw())
        else:
            img_seq_bg,IFScube_seq_bg = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,Target=targ_bg,
                                 bg_off = bkg_off,extraction=extraction,shot_off=False,
                                 verbose=verbose,medium=self.med,vortex=False,dn_bkg=dn_bkg,bgscale=bgscale,**self._bg_kw())

        #if vortex==True:    
        #    img_seq_bg_c,IFScube_seq_bg_c = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,Target=targ_bg,
        #                         bg_off = bkg_off,extraction=extraction,shot_off=True,
        #                         verbose=verbose,medium=self.med,vortex=True)
        #print('max of datacube:',np.max(IFScube_seq))
        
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



 
    def point_snr_cube(self,targ=None,cube=None,
             inst_emissivities = [0.4],inst_temps = [277*u.K],
             dit=1,nexps=1,extraction=None,
             vapor = 1.0, airmass = 1.0, change_psfs=False,
             verbose=False,skytrans_off=False,bkg_off=False,
             xc=None,yc=None,skip_conv=False,dn_bkg=0,
             fixpsf=False,bgscale=1.0):

        if xc==None:
            if self.med==True:
                yc=9
                xc=8
            else:
                yc=54
                xc=54
            if self.drp:                     # DRP grid: optical axis at the centre lenslet
                yc=self.grid[0]//2
                xc=self.grid[1]//2
            
        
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
                    'ProjMat':self.pmat,
                    'ProjLams':self.plams,
                    'RectMat':self.rmat,
                    'C2RectMat':self.c2rmat,
                    'RectLams':self.rlams,
                    'ResMode':self.res,
                    'PSF':self.PSF
                    }
            
        self.args.update(self.drp_args)
        self.fp = FocalPlane(self.args, self.gain)

        if targ!=None:
            #print('target')
            res = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,Target=targ,
                                 extraction=extraction,shot_off=True,
                                 verbose=verbose,medium=self.med,dn_bkg=dn_bkg,
                                 skip_conv=skip_conv,fixpsf=fixpsf,bgscale=bgscale)
            
            img_seq,IFScube_seq = res

            
            targ_bg = Target(np.linspace(1.8,5.4,1000),np.zeros(1000))
            img_seq_bg,IFScube_seq_bg = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,Target=targ_bg,
                                 extraction=extraction,shot_off=True,
                                 verbose=verbose,medium=self.med,vortex=False,
                                dn_bkg=dn_bkg,fixpsf=fixpsf,bgscale=bgscale,**self._bg_kw())
            #print('max targ+bg val: ',np.max(IFScube_seq))
            #print('max bg val: ',np.max(IFScube_seq_bg))


        elif cube!=None:   
            #print('cube')
            img_seq,IFScube_seq = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,cube=cube,
                                                 extraction=extraction,shot_off=True,
                                                 verbose=verbose,medium=self.med,dn_bkg=dn_bkg,
                                                 skip_conv=skip_conv,fixpsf=fixpsf,bgscale=bgscale)

        

            img_seq_bg,IFScube_seq_bg = self.fp.get_fp(dit*u.s,nexps,self.pmat,self.rmat,
                                                        cube=np.zeros(cube.shape)*u.erg/u.cm/u.cm/u.s/u.um,
                                                        extraction=extraction,shot_off=True,
                                                        verbose=verbose,medium=self.med,dn_bkg=dn_bkg,
                                                       vortex=False,fixpsf=fixpsf,bgscale=bgscale,**self._bg_kw())

        bkgsub_cube = IFScube_seq-IFScube_seq_bg
        #print('max bgsub val: ',np.max(bkgsub_cube))
        
        SNRcube_seq = []
        SNRlist_seq = []
        for nn in range(nexps):
            SNRcube = calc_SNR_cube(bkgsub_cube[nn],IFScube_seq_bg[nn])
            SNRcube_seq.append(SNRcube)
            if self.med==True:
                SNRlist = calc_SNR_lam_ap_med(bkgsub_cube[nn],IFScube_seq_bg[nn],self.rlams,yc=yc,xc=xc,**self._grid_kw())
            else:
                SNRlist = calc_SNR_lam_ap(bkgsub_cube[nn],IFScube_seq_bg[nn],self.rlams,yc=yc,xc=xc,**self._grid_kw())
            SNRlist_seq.append(SNRlist)
        SNRcube_seq = np.array(SNRcube_seq)
        SNRlist_seq = np.array(SNRlist_seq)
        return SNRcube_seq, SNRlist_seq, self.rlams
            