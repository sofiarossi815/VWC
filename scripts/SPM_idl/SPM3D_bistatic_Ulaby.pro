pro SPM3D_bistatic_Ulaby
;; SPM (Ulaby et al., 1982): 1st order bistatic scattering, in the plane of incidence
;; version for 2D surfaces

;; List of input quantities
    ;; frequency                                         : freq_Ghz
    ;; (magnetic) permeability (i.e. mur=1)              :  mur
    ;; (electric) permittivity (complex)                 : eps=reps +j ieps
    ;; incidence angle                                   : theta_i
    ;; flag selecting the ACF (Gaussian=0, exponential=1): aut_c
    ;; corrletion length                                 : lcorr
    ;; height rms                                        : sig


;;  read input from SPM2D_input.dat
;;  openr,1,'SPM2_input.dat'

    freq_Ghz=double(4.5)  ;5.3
    c_light=double(30.)        ;; light speed
    lambda=double(c_light/freq_GHz)
    k=double(!Dpi*2./lambda)

    mur=double(1.)
    reps=double(10.5); 8.7)
    ieps=double(-0.8) ;-2.8)
;;  Attention
 ; reps=double( 10.^6)
  ;  ieps=double( 0.)
    eps=dcomplex(reps,ieps)

    lcorr=double(1.5)
    sig=double(0.025)
    aut_c=1  ;0 (gaussian) or 1 (exponential)

    theta_i=-40.
    theta_s=-89.+indgen(179)
    nn_back=where(theta_s eq theta_i)

    theta_i=double(theta_i*!DTOR)
    theta_s=double(theta_s*!DTOR)
;;  working parameters


    kx= k*sin(theta_i)
    kz= k*cos(theta_i)
    ksx=-k*sin(theta_s)
    ksz= k*cos(theta_s)

  ;  window,2,xsize=1200,ysize=600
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

            if (aut_c eq 0) then begin
               kdx=ksx-kx
               wexp=gauss_pow_spect(lcorr,kdx)
            end else if (aut_c eq 1) then begin
               kdx=ksx-kx
               wexp=exp_pow_spect(lcorr,kdx)
            end

       alfaHH=calc_alfaHH(theta_i,theta_s,k,eps,mur)
       alfaVV=calc_alfaVV(theta_i,theta_s,k,eps,mur)

    ;; 3D scattering coefficient

     scatt_HH=8.*(k^4)*(abs(sig*cos(theta_i)*cos(theta_s)*alfaHH)^2)*wexp
     scatt_VV=8.*(k^4)*(abs(sig*cos(theta_i)*cos(theta_s)*alfaVV)^2)*wexp

    scatt_HH=10.*alog10(scatt_HH)
    scatt_VV=10.*alog10(scatt_VV)

 ;   print,'back. sigma HH=',scatt_HH(nn_back),round(theta_s(nn_back)*180./!pi)
 ;   print,'back. sigma VV=',scatt_VV(nn_back),round(theta_s(nn_back)*180./!pi)

    !y.style=1
    !x.style=1
    theta_s=-89.+indgen(179)
   max_sigma=max([scatt_HH,scatt_VV])
    min_sigma=min([scatt_HH,scatt_VV])
  ;  plot,/nodata,[-90,90],[max_sigma+10,min_sigma-10]
  ;  oplot,theta_s,scatt_HH,linestyle=3,thick=1,color=yellow ;green  ;psym=2,symsize=1.
  ;  oplot,theta_s,scatt_VV,linestyle=6,thick=1,color=green  ;psym=4,symsize=1.

    oplot,theta_s,scatt_HH,psym=4,symsize=.5,color=yellow ;green  ;psym=2,symsize=1.
    oplot,theta_s,scatt_VV,psym=5,symsize=.5,color=green  ;psym=4,symsize=1.
    end

    function calc_alfaHH,theta_i,theta_s,k,eps,mur
    ;;sempre  cos(phi_s)=!pi
    print,'eps=',eps,'   mur=',mur

    kprimez=dcomplex(sqrt(eps*mur-sin(theta_s)^2))
    kz     =dcomplex(sqrt(eps*mur-sin(theta_i)^2))

    alfahh=-((kprimez*kz+mur*sin(theta_i)*sin(theta_s))*(mur-1)-$
              mur*mur*(eps-1.))/((mur*cos(theta_s)+kprimez)*(mur*cos(theta_i)+kz))

    return,alfahh
    end

    function calc_alfaVV,theta_i,theta_s,k,eps,mur
    ;;sempre  cos(phi_s)=!pi
    kprimez=dcomplex(sqrt(eps*mur-sin(theta_s)^2))
    kz     =dcomplex(sqrt(eps*mur-sin(theta_i)^2))

    alfavv=-((kprimez*kz+eps*sin(theta_i)*sin(theta_s))*(eps-1)-$
              eps*eps*(mur-1.))/((eps*cos(theta_s)+kprimez)*(eps*cos(theta_i)+kz))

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