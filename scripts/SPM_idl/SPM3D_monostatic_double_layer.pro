pro SPM3D_monostatic_double_layer
;; SPM (Ulaby et al., 1982): 1st order bistatic scattering, in the plane of incidence
;; version for 2D surfaces
;; double layer: M. Fuks, IGARSS, 1998, pp. 1455-1459
;; List of input quantities
    ;; frequency                                         : freq_Ghz
    ;; (magnetic) permeability (i.e. mur=1)              :  mur
    ;; (electric) permittivity 1st layer (complex)                 : eps=reps +j ieps
    ;; (electric) permittivity 2nd layer (complex)                 : eps1=reps1 +j ieps1
    ;; DD                                                : depth of 1st layer (cm)
    ;; incidence angle                                   : theta_i
    ;; flag selecting the ACF (Gaussian=0, exponential=1): aut_c
    ;; corrletion length                                 : lcorr
    ;; height rms                                        : sig


    freq_Ghz=double(1.3)  ;5.3
    c_light=double(30.)        ;; light speed
    lambda=double(c_light/freq_GHz)
    k=double(!Dpi*2./lambda)

    mur=double(1.)
    reps=double( 3.2) & ieps=double(0.01)
    reps1=double(10e^5) & ieps1=double(0.)

 ;;  Attention
 ;   reps=double( 10.^6)
 ;   ieps=double( 0.)
    eps=dcomplex(reps,ieps)
    eps1=dcomplex(reps1,ieps1)

    lcorr=double(15.)
    sig=double(1.5)

    DD=100.d0
    aut_c=1  ;0 (gaussian) or 1 (exponential)

    nn_theta_i=89
    theta_i=1.+findgen(nn_theta_i)
    theta_s=theta_i

    theta_i=double(theta_i*!DTOR)
    theta_s=double(theta_s*!DTOR)
;;  working parameters

    kx= k*sin(theta_i)
    kz= k*cos(theta_i)
    ksx=-k*sin(theta_s)
    ksz= k*cos(theta_s)

    window,1,xsize=500,ysize=500
    loadct,11
    red=13000
    green=1500000
    blue=13940000
    green_light=55903829294
    green_light=14903874285450
    yellow=55903829214
    blue_light=55903829214
    pink=13940000
    viola=4903879285450 ;55903829214
    purple=viola
    red=13000
    green=1500000
    blue=13940000

    scatt_HH=dblarr(nn_theta_i)
    scatt_VV=dblarr(nn_theta_i)

            if (aut_c eq 0) then begin
               kdx=ksx-kx
               wexp=gauss_pow_spect(lcorr,kdx)
            end else if (aut_c eq 1) then begin
               kdx=ksx-kx
               wexp=exp_pow_spect(lcorr,kdx)
            end

       alfaHH=calc_alfaHH(theta_i,theta_s,k,eps,mur)
       alfaVV=calc_alfaVV(theta_i,theta_s,k,eps,mur)

       alfaHH_double_layer=calc_alfaHH_double_layer(theta_i,theta_s,k,eps,mur,eps1,DD)
       alfaVV_double_layer=calc_alfaVV_double_layer(theta_i,theta_s,k,eps,mur,eps1,DD)

    ;; 3D scattering coefficient
     scatt_HH=8.*(k^4)*(abs(sig*cos(theta_i)*cos(theta_s)*alfaHH)^2)*wexp
     scatt_VV=8.*(k^4)*(abs(sig*cos(theta_i)*cos(theta_s)*alfaVV)^2)*wexp

     scatt_HH_double_layer=8.*(k^4)*(abs(sig*cos(theta_i)*cos(theta_s)*alfaHH_double_layer)^2)*wexp
     scatt_VV_double_layer=8.*(k^4)*(abs(sig*cos(theta_i)*cos(theta_s)*alfaVV_double_layer)^2)*wexp

    plot,/nodata,[0,90],[0,15]
   ;; oplot,scatt_HH_double_layer/scatt_HH,linestyle=4,thick=2,color=green  ;psym=2,symsize=1.
   ;; oplot,scatt_VV_double_layer/scatt_VV,linestyle=4,thick=2,color=yellow  ;psym=4,symsize=1.
   oplot,10.*alog10(scatt_HH_double_layer/scatt_HH),linestyle=4,thick=2,color=green  ;psym=2,symsize=1.
   oplot,10.*alog10(scatt_VV_double_layer/scatt_VV),linestyle=4,thick=2,color=yellow  ;psym=4,symsize=1.

    ;oplot,10.*alog10(abs(alfaHH_double_layer/alfaHH)^2),linestyle=4,thick=2,color=green  ;psym=2,symsize=1.
    ;oplot,10.*alog10(abs(alfaVV_double_layer/alfaVV)^2),linestyle=4,thick=2,color=yellow  ;psym=4,symsize=1.


    scatt_HH=10.*alog10(scatt_HH) & scatt_VV=10.*alog10(scatt_VV)
    scatt_HH_double_layer=10.*alog10(scatt_HH_double_layer) & scatt_VV_double_layer=10.*alog10(scatt_VV_double_layer)

    !y.style=1
    !x.style=1
    window,2,xsize=500,ysize=500
    theta_i=indgen(nn_theta_i)
    max_sigma=max([scatt_HH_double_layer,scatt_VV_double_layer])
    min_sigma=min([scatt_HH_double_layer,scatt_VV_double_layer])
    plot,/nodata,[0,90],[max_sigma,min_sigma]

    oplot,theta_i,scatt_HH,linestyle=2,thick=2,color=green  ;psym=2,symsize=1.
    oplot,theta_i,scatt_VV,linestyle=2,thick=2,color=yellow  ;psym=4,symsize=1.
    oplot,theta_i,scatt_HH_double_layer,linestyle=4,thick=2,color=green  ;psym=2,symsize=1.
    oplot,theta_i,scatt_VV_double_layer,linestyle=4,thick=2,color=yellow  ;psym=4,symsize=1.



    end

    function calc_alfaHH,theta_i,theta_s,k,eps,mur
     ;; modified sept, 2007

    sn=sin(theta_i) & cs=cos(theta_i)
    snp=sn/sqrt(eps) & csp=sqrt(1.-snp^2)

    alfahh=-(cs-sqrt(eps-sn^2))/(cs+sqrt(eps-sn^2))

    return,alfahh
    end

    function calc_alfaVV,theta_i,theta_s,k,eps,mur
     ;; modified sept, 2007

    sn=sin(theta_i) & cs=cos(theta_i)
    snp=sn/sqrt(eps) & csp=sqrt(1.-snp^2)

    alfaVV=(1.-eps)*(sn^2+csp^2)/(sqrt(eps)*cs+csp)^2
    return,alfavv
    end

    function exp_pow_spect,lcorr,kdx

    ;; 3D
    wexp=double(lcorr*lcorr*(1.+(kdx*lcorr)* $
         (kdx*lcorr))^(-1.5))

    return, wexp
    end

    function gauss_pow_spect,lcorr,kdx

    ;; 3D
    wexp=double(lcorr*lcorr*exp(-(kdx*lcorr)* $
         (kdx*lcorr)/4.)/2.)

    return,wexp
    end

    function calc_alfaHH_double_layer,theta_i,theta_s,k,eps,mur,eps1,DD
   ;; modified sept, 2007

    sn=sin(theta_i) & cs=cos(theta_i)
    snp=sn/sqrt(eps) & csp=sqrt(1.-snp^2)
    alfahh=-(cs-sqrt(eps-sn^2))/(cs+sqrt(eps-sn^2))

    beta=float(sqrt(eps-sn^2)) & gamma=imaginary(sqrt(eps-sn^2))
    fi=2.*k*DD*beta

    RHH=-alfahh
    R1HH=(sqrt(eps)*csp-sqrt(eps1-sn^2))/(sqrt(eps)*csp+sqrt(eps1-sn^2))
    R1HHtilde=R1HH*exp(-2.*k*DD*gamma)*complex(cos(fi),sin(fi))

;;  alfaHH_double_layer=alfaHH*((1.+R1HHtilde)/(1.+RHH*R1HHtilde))^2 ;; eq. (6) Fuk's

    Capfi=float(2.*k*DD*(beta+complex(0,1.)*gamma))
    T21H=(2.*sqrt(eps-sn^2))/(cs+sqrt(eps-sn^2))
    alfaHH_double_layer=(alfaHH)*sqrt(1.+4.*exp(-2.*k*DD*gamma)*abs(R1HH*T21H)^2)    ;; eq. (18) Fuks

    return,alfahh_double_layer
    end

    function calc_alfaVV_double_layer,theta_i,theta_s,k,eps,mur,eps1,DD
     ;; modified sept, 2007

    sn=sin(theta_i) & cs=cos(theta_i)
    snp=sn/sqrt(eps) & csp=sqrt(1.-snp^2)

    alfaVV=(1.-eps)*(sn^2+csp^2)/(sqrt(eps)*cs+csp)^2

    beta=float(sqrt(eps-sn^2)) & gamma=imaginary(sqrt(eps-sn^2))
    fi=2.*k*DD*beta
    RVV=(eps*cs-sqrt(eps-sn^2))/(eps*cs+sqrt(eps-sn^2))
    R1VV=(eps1*csp-sqrt(eps*(eps1-sn^2)))/(eps1*csp+sqrt(eps*(eps1-sn^2)))
    R1VVtilde=R1VV*exp(-2.*k*DD*gamma)*complex(cos(fi),sin(fi))

    ratio=(sn^2-csp^2)/(sn^2+csp^2)
;;  alfaVV_double_layer=alfaVV*(1.+R1VVtilde^2+2.*R1VVtilde*ratio)/(1.+RVV*R1VVtilde)^2  ;; eq. (10) Fuk's

    Capfi=float(2.*k*DD*(beta+complex(0,1.)*gamma))
    T21V=(2.*csp*(sn^2-sqrt(eps)*cs*csp))/((csp+sqrt(eps)*cs)*(sn^2+csp^2))
    alfaVV_double_layer=alfaVV*sqrt(1.+4.*exp(-2.*k*DD*gamma)*abs(R1VV*T21V)^2)    ;; eq. (18) Fuks

    return,alfavv_double_layer
    end
