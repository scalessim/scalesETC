from scipy.ndimage import shift
import astropy.io.fits as pyfits
import matplotlib.pyplot as plt
import numpy as np
import astropy.units as u
from ipywidgets import IntProgress,Label
from IPython.display import display
from copy import deepcopy
from scipy.sparse.linalg import lsmr


class FocalPlane:
    def __init__(self, args, gain=40.):

        self.gain = gain #e/DN
        self.SkyBG = args['SkyBG']
        self.SkyTrans = args['SkyTrans']
        self.Inst = args['InstTransEm']
        self.QE = args['QE']
        self.Filter = args['Filter']
        self.pmat = args['ProjMat']
        self.lam = args['ProjLams']
        self.rmat = args['RectMat']
        self.c2rmat = args['C2RectMat']
        self.rlam = args['RectLams']
        self.res = args['ResMode']
        self.PSF = args['PSF']

        self.area = 76. * u.m**2 ###collecting area of telescope

        if self.res == 'Med-Res':
            self.num_spaxel = 18
            self.fov = 0.34*0.36*(u.arcsec)**2
        else:
            self.num_spaxel = 108
            self.fov = 2.16*2.16*(u.arcsec)**2
        self.dlam = self.lam[1]-self.lam[0] ###dlam of oversampled wavelength

        # DRP-grid mode (SCALES(..., drp=True)): lenslet grids, matrices and extraction as in the DRP.
        # The scene/PSF grid is the projection matrix's (ny, nx) (LowRes 120 x 120, MedRes 17 x 18),
        # extracted cubes have the DRP rectmat's shape, and the background per spaxel uses the
        # spaxel solid angle (SpaxelScale**2) instead of fov / num_spaxel**2.
        self.drp = args.get('DRPGrid', False)
        if self.drp:
            self.grid = tuple(int(n) for n in args['ProjShape'][1:])
            self.rect_shape = tuple(int(n) for n in args['RectShape'])
            self.spaxel_scale = args.get('SpaxelScale', 0.02*u.arcsec)
            self.read_noise_dn = args.get('ReadNoiseDN', 0.0)
            self.drp_var = None
            self.drp_var_nc = None

        # extraction weights for 'horne' / 'chi2_lenslet' on the original grid, and DRP-grid mode
        self.read_noise_dn = args.get('ReadNoiseDN', 0.0)
        self.drp_vars = None
        self._c2_profiles = None



    def get_fp(self, dit, nexps, pmat, rmat,
               Target=None, cube=None, shot_off=False,
               bg_off=False, verbose=False,return_phots=False,
               medium=False, vortex=False,extraction=None,
               skip_conv=False,dn_bkg=0,fixpsf=False,
               skip_lsf=False,bgscale=1.0,var_image=None):
        # var_image (DRP-grid mode only): per-pixel variance (DN^2) for the extraction weights. By
        # default each frame's noiseless image + read noise^2 is used and kept in self.drp_var; pass
        # it back for a background frame so that target and background are extracted with the same
        # weights and the background cancels exactly on subtraction.
        # extraction: 'aperture' (original grid only: aperture sum with the _ones rectmat),
        # 'horne' (optimal extraction), 'chi2' (original grid: unweighted whole-detector fit;
        # DRP grid: same as 'chi2_lenslet') or 'chi2_lenslet' (per-lenslet weighted fit).
        # None = 'horne' on both grids.
        if extraction is None:
            extraction = 'horne'
        if extraction == 'optimal':
            raise ValueError("extraction='optimal' is not an option: use 'aperture' (aperture sum, "
                             "original grid only) or 'horne' (optimal extraction)")


        self.skybg = self.SkyBG.resample(self.lam) * self.fov / self.num_spaxel**2
        self.instbg = self.Inst.get_em(self.lam) * self.fov / self.num_spaxel**2

        #plt.plot(self.lam,skybg)
        #plt.show()

        if medium==True:
            self.skybg = self.SkyBG.resample(self.lam) * self.fov / (self.num_spaxel*(self.num_spaxel-1))
            self.instbg = self.Inst.get_em(self.lam) * self.fov / (self.num_spaxel*(self.num_spaxel-1))

        if self.drp:
            self.skybg = self.SkyBG.resample(self.lam) * self.spaxel_scale**2
            self.instbg = self.Inst.get_em(self.lam) * self.spaxel_scale**2


        #plt.plot(self.lam,skybg)
        #plt.plot(self.lam,instbg)
        #plt.show()


        qe = self.QE.get_qe(self.lam)

        filtertrans = self.Filter.interp(self.lam)
        skytrans = self.SkyTrans.resample(self.lam)
        teltrans,insttrans = self.Inst.get_trans(self.lam)
        self.trans = teltrans*insttrans*filtertrans*skytrans

        # plt.plot(self.lam,self.trans)
        # plt.show()

        # plt.plot(self.lam,self.trans)
        # plt.yscale('log')
        # plt.show()



        bg_spec_in_phot = dit*(teltrans*insttrans*filtertrans*self.skybg + insttrans*filtertrans*self.instbg) * self.dlam * self.area.to(u.cm**2) * bgscale
        bg_spec_in_dn = bg_spec_in_phot*qe / self.gain / u.electron 

        # plt.plot(self.lam,bg_spec_in_dn)
        # plt.yscale('log')
        # plt.show()

        


        #plt.plot(self.lam,bg_spec_in_phot)
        #plt.show()

        #print(np.sum(bg_spec_in_phot))
        #print(np.sum(bg_spec_in_dn))

        #print(self.dlam)
        #plt.plot(self.lam,bg_spec_in_dn)

        #plt.plot(self.lam,bg_spec_in_phot)
        #plt.show()
        #print(bg_spec_in_phot)
        #stop

        IFScube_seq = np.zeros((nexps,len(self.rlam), self.num_spaxel, self.num_spaxel))
        if vortex==True:
            IFScube_seq_nc = np.zeros((nexps,len(self.rlam), self.num_spaxel, self.num_spaxel))
            if medium==True:
                IFScube_seq_nc = np.zeros((nexps,len(self.rlam), self.num_spaxel, self.num_spaxel-1))

            img_seq_nc = np.zeros([nexps,2048,2048])
        if medium==True:
            IFScube_seq = np.zeros((nexps,len(self.rlam), self.num_spaxel, self.num_spaxel-1))
        img_seq = np.zeros([nexps,2048,2048])
        if self.drp:
            IFScube_seq = np.zeros((nexps,)+self.rect_shape)
            if vortex==True:
                IFScube_seq_nc = np.zeros((nexps,)+self.rect_shape)


        for nexp in range(nexps):
            img = np.ones((len(self.lam), self.num_spaxel, self.num_spaxel))
            if medium==True:
                img = np.ones((len(self.lam), self.num_spaxel, self.num_spaxel-1))
            if self.drp:
                img = np.ones((len(self.lam),)+self.grid)
            psf_nout = self.grid if self.drp else None

            if skip_conv==False:
                if vortex==True:
                    psf_nc, psf = self.PSF.PSF_sequence(nframes=1, vortex=vortex, med=medium, fixpsf=fixpsf, nout=psf_nout)
                    print(psf_nc.shape,psf.shape)
                    img_nc = np.ones((len(self.lam), self.num_spaxel, self.num_spaxel))
                    if medium==True:
                        img_nc = np.ones((len(self.lam), self.num_spaxel, self.num_spaxel-1))
                    if self.drp:
                        img_nc = np.ones((len(self.lam),)+self.grid)

                else:
                    psf = self.PSF.PSF_sequence(nframes=1, vortex=vortex, med=medium, fixpsf=fixpsf, nout=psf_nout)
                    #plt.imshow(psf[0,0])
                    #plt.colorbar()
                    #plt.show()
                    #stop

            if not bg_off:
                #print('adding bkg')
                if return_phots == True:
                    img = img * bg_spec_in_phot[:,None,None].value
                    if vortex == True:
                        img_nc = img_nc * bg_spec_in_phot[:,None,None].value
                else:
                    img = img * bg_spec_in_dn[:, None, None].si.value
                    if vortex == True:
                        img_nc = img_nc * bg_spec_in_dn[:, None, None].si.value
            else:
                #print('no bkg added')
                img[:] = 0.0

            if Target is not None:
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

                #plt.imshow(psf[0,0])
                #plt.colorbar()
                #plt.show()
                #stop
                #plt.plot(self.lam,source_spec_in_phot)
                #plt.show()
                #print(source_spec_in_phot)
                if return_phots == True:
                    img += psf[0] * source_spec_in_phot[:, None, None].value
                    if vortex == True:
                        img_nc += psf_nc[0] * source_spec_in_phot[:, None, None].value
                else:
                    img += psf[0] * source_spec_in_dn[:, None, None].si.value
                    if vortex ==True:
                        img_nc += psf_nc[0] * source_spec_in_dn[:, None, None].si.value


            if cube is not None:
                if len(cube.shape)==4: dcube4=True
                else: dcube4=False
                h = 6.621e-27*u.cm*u.cm*u.g/u.s
                c = 2.9979e10*u.cm/u.s
                lamscm = self.lam.to(u.cm)
                cube2 = []
                if dcube4==False:
                    for x in range(len(cube)): #this expects the cube to not have an nexp dimension!
                        tmp = cube[x].to(u.cm*u.cm*u.g/u.s/u.s/u.cm/u.cm/u.micron/u.s) * lamscm[x] / h / c * u.ph
                        cube2.append(tmp)
                    cube2 = np.array(cube2)
                else:
                    for x in range(len(cube[nexp])):
                        tmp = cube[nexp,x].to(u.cm*u.cm*u.g/u.s/u.s/u.cm/u.cm/u.micron/u.s) * lamscm[x] / h / c * u.ph
                        cube2.append(tmp)
                    cube2 = np.array(cube2)
                mult_phot = dit*self.trans * self.dlam * self.area.to(u.cm**2)
                mult_dn = mult_phot * qe / self.gain / u.electron
                if return_phots == True:
                    img += (cube2 * mult_phot[:, None, None]).value
                else:
                    img += (cube2 * mult_dn[:, None, None]).value
                    #print('scaling cube')
                if skip_conv == False: img = self.PSF.convolve(psf,img)

            img_flat = np.matrix(img.reshape(np.prod(img.shape),1))
            if vortex == True:
                img_nc_flat = np.matrix(img_nc.reshape(np.prod(img_nc.shape),1))
                image_nc = np.array(pmat*img_nc_flat).reshape([2048,2048])
                image_nc+=dn_bkg*dit.value

            #print(np.max(source_spec_in_dn))
            #print(np.max(img))
            #print(np.max(img_flat))
            image = np.array(pmat*img_flat).reshape([2048,2048])
            #print(np.max(image))
            image+=dn_bkg*dit.value
            #print(np.max(image))
            #print('sum of projected detector image:',np.sum(image))
            if self.drp or extraction in ('horne', 'chi2_lenslet'):
                # extraction weights from the noiseless frame (same units as the image, which is
                # Poisson-sampled below as it is) plus read noise, or the variance passed in
                # (one image, or one per exposure as kept in self.drp_vars)
                if nexp == 0:
                    self.drp_vars = []
                v_in = None
                if var_image is not None:
                    v_in = var_image[nexp] if (isinstance(var_image, (list, tuple)) or np.ndim(var_image) == 3) else var_image
                if v_in is not None:
                    self.drp_var = v_in
                else:
                    self.drp_var = np.clip(image, 0, None) + self.read_noise_dn**2
                self.drp_vars.append(self.drp_var)
                if vortex == True:
                    if v_in is not None:
                        self.drp_var_nc = v_in
                    else:
                        self.drp_var_nc = np.clip(image_nc, 0, None) + self.read_noise_dn**2
            if shot_off==False:
                image = np.random.poisson(image)
                if vortex == True:
                    image_nc = np.random.poisson(image_nc)

            img_seq[nexp] = image
            if vortex == True:
                img_seq_nc[nexp] = image_nc

            if self.drp:
                IFScube = self.drp_extract(image, self.drp_var, rmat, extraction)
                if vortex == True:
                    IFScube_nc = self.drp_extract(image_nc, self.drp_var_nc, rmat, extraction)
            if (not self.drp) and extraction in ('horne', 'chi2_lenslet'):
                IFScube = self.c2_extract(image, self.drp_var, extraction, medium)
                if vortex == True:
                    IFScube_nc = self.c2_extract(image_nc, self.drp_var_nc, extraction, medium)
            if extraction=='aperture' and not self.drp:
                detim_flat = np.matrix(image.reshape(np.prod(image.shape),1))
                if medium==False:
                    IFScube = np.array(rmat*detim_flat).reshape([len(self.rlam),108,108])
                else:
                    IFScube = np.array(rmat*detim_flat).reshape([len(self.rlam),18,17])
                if vortex==True:
                    detim_nc_flat = np.matrix(image_nc.reshape(np.prod(image.shape),1))
                    if medium==False:
                        IFScube_nc = np.array(rmat*detim_nc_flat).reshape([len(self.rlam),108,108])
                    else:
                        IFScube_nc = np.array(rmat*detim_nc_flat).reshape([len(self.rlam),18,17])
            if extraction=='chi2' and not self.drp:
                detim_flat = np.matrix(image.reshape(np.prod(image.shape),1))
                startcube = np.array(rmat*detim_flat).flatten()
                d_prime = image.flatten()
                R_prime = self.c2rmat
                res_sp = lsmr(R_prime, d_prime,x0=startcube)
                resids = np.array(R_prime*res_sp[0]).reshape([2048,2048])-image
                plt.imshow(resids)
                plt.ylim(1000,1100)
                plt.xlim(1000,1100)
                plt.colorbar()
                plt.show()

                if medium==False:
                    IFScube = res_sp[0].reshape([len(self.rlam),108,108])
                else:
                    IFScube = res_sp[0].reshape([len(self.rlam),18,17])
            

            IFScube_seq[nexp] = IFScube
            if vortex == True:
                IFScube_seq_nc[nexp] = IFScube_nc
        
        # plt.imshow(img_seq[0])
        # plt.xlim(924,1124)
        # plt.ylim(924,1124)
        # plt.colorbar()
        # plt.show()

        # plt.imshow(np.min(IFScube_seq[0],axis=0))
        # plt.colorbar()
        # plt.show()
        # stop
        if vortex == True:
            return img_seq, img_seq_nc, IFScube_seq, IFScube_seq_nc
        else:
            return img_seq, IFScube_seq

    def drp_extract(self, image, var, rmat, extraction='horne'):
        """Extract a detector image into a DRP-shaped cube (DRP-grid mode) as the DRP does:
        'horne' = Horne optimal extraction with the OPT rectmat (rmat, (N_cube, N_det));
        'chi2_lenslet' (or 'chi2') = per-lenslet weighted least squares with the C2 rectmat
        (self.c2rmat, (N_det, N_cube)), started from the Horne fluxes. There is no 'aperture'
        extraction on the DRP grid. Lenslets with no usable pixels are set to 0."""
        from .drp_extract import optimal_extract_horne, solve_weighted_lsq_per_lenslet
        extraction = {'chi2': 'chi2_lenslet'}.get(extraction, extraction)
        if extraction not in ('horne', 'chi2_lenslet'):
            raise ValueError(f"DRP-grid extraction must be 'horne' or 'chi2_lenslet' "
                             f"('chi2'), got {extraction!r}")
        flux, _ = optimal_extract_horne(rmat, image, np.sqrt(var))
        if extraction == 'chi2_lenslet':
            if self.c2rmat is None:
                raise ValueError('chi2 extraction needs the DRP C2 rectmat ({key}_rect_c2.npz)')
            flux = solve_weighted_lsq_per_lenslet(self.c2rmat, image, var, flux, self.rect_shape)
        elif extraction != 'horne':
            raise ValueError(f"DRP-grid extraction must be 'horne' or 'chi2_lenslet' "
                             f"('chi2'), got {extraction!r}")
        return np.nan_to_num(flux).reshape(self.rect_shape)

    def c2_extract(self, image, var, extraction='horne', medium=False):
        """DRP-style extraction on the original ETC grid with its existing C2 rectmat
        (data/rectmats/{key}_c2.npz, (N_det, N_cube) unit-sum profiles: the projection matrix
        averaged over each channel's wavelength samples):
        'horne' = Horne optimal extraction with profiles C2.T;
        'chi2_lenslet' = per-lenslet variance-weighted least squares with C2, started from Horne.
        (extraction='aperture' is the original aperture sum with the _ones rectmat, and 'chi2'
        the original unweighted whole-detector fit.) Lenslets with no usable pixels are set to 0.
        Horne cubes overcount continuum flux where neighbouring channels' templates overlap (as
        DRP Horne cubes do); 'chi2_lenslet' conserves flux."""
        from .drp_extract import optimal_extract_horne, solve_weighted_lsq_per_lenslet
        if self.c2rmat is None:
            raise ValueError(f"extraction={extraction!r} needs the C2 rectmat (data/rectmats/<key>_c2.npz)")
        if medium:
            shape = (len(self.rlam), self.num_spaxel, self.num_spaxel-1)
        else:
            shape = (len(self.rlam), self.num_spaxel, self.num_spaxel)
        if self._c2_profiles is None:
            self._c2_profiles = self.c2rmat.T.tocsr()
        flux, _ = optimal_extract_horne(self._c2_profiles, image, np.sqrt(var))
        if extraction == 'chi2_lenslet':
            flux = solve_weighted_lsq_per_lenslet(self.c2rmat, image, var, flux, shape)
        return np.nan_to_num(flux).reshape(shape)


