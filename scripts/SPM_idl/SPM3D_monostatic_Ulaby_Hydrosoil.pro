pro SPM3D_monostatic_Ulaby_Hydrosoil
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

    freq_Ghz=double(5.5)  ;1.25)  ;5.3
    c_light=double(30.)        ;; light speed
    lambda=double(c_light/freq_GHz)
    k=double(!Dpi*2./lambda)

    mur=double(1.)
    reps=double( 7.87)
    ieps=double(1.31)
 ;;  Attention
 ;   reps=double( 10.^6)
 ;   ieps=double( 0.)
    eps=dcomplex(reps,ieps)

    lcorr=double(3.7/k)
    sig=double(1.3/k)
    aut_c=1  ;0 (gaussian) or 1 (exponential)

print, "lambda=",lambda, " sig=",sig," lcorr=",lcorr, "reps=",reps

    nn_theta_i=70
    theta_i=indgen(nn_theta_i)
    ;theta_i=[55.18]
    theta_s=theta_i

    theta_i=double(theta_i*!DTOR)
    theta_s=double(theta_s*!DTOR)
;;  working parameters

    kx= k*sin(theta_i)
    kz= k*cos(theta_i)
    ksx=-k*sin(theta_s)
    ksz= k*cos(theta_s)

    window,3,xsize=500,ysize=700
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
    ;; 3D scattering coefficient

     scatt_HH=8.*(k^4)*(abs(sig*cos(theta_i)*cos(theta_s)*alfaHH)^2)*wexp
     scatt_VV=8.*(k^4)*(abs(sig*cos(theta_i)*cos(theta_s)*alfaVV)^2)*wexp

    scatt_HH=10.*alog10(scatt_HH)
    scatt_VV=10.*alog10(scatt_VV)

ang=57
print, 180.*theta_i(ang)/!pi,scatt_HH(ang), scatt_VV(ang)
;stop

    !y.style=1
    !x.style=1
      theta_i=indgen(nn_theta_i)
      max_sigma=max([scatt_HH,scatt_VV])
    min_sigma=min([scatt_HH,scatt_VV])
    plot,/nodata,[0,80],[max_sigma+10,min_sigma-10]
    ;plot,/nodata,[0,70],[20,-40]
    oplot,theta_i,scatt_HH,linestyle=2,thick=2,color=green  ;psym=2,symsize=1.
    oplot,theta_i,scatt_VV,linestyle=5,thick=2,color=yellow  ;psym=4,symsize=1.

    end

    function calc_alfaHH,theta_i,theta_s,k,eps,mur
    ;;sempre  cos(phi_s)=!pi
    print,'eps=',eps,'   mur=',mur

    kprimez=dcomplex(sqrt(eps*mur-sin(theta_s)^2))
    kz     =dcomplex(sqrt(eps*mur-sin(theta_i)^2))

    ;alfahh=-((kprimez*kz+mur*sin(theta_i)*sin(theta_s))*(mur-1)-$
    ;          mur*mur*(eps-1.))/((mur*cos(theta_s)+kprimez)*(mur*cos(theta_i)+kz))

    ;; modified dec 01, 2006
    alfahh=(1-eps)/(cos(theta_i)+sqrt(eps-sin(theta_i)^2))^2
    return,alfahh
    end

    function calc_alfaVV,theta_i,theta_s,k,eps,mur
    ;;sempre  cos(phi_s)=!pi
    kprimez=dcomplex(sqrt(eps*mur-sin(theta_s)^2))
    kz     =dcomplex(sqrt(eps*mur-sin(theta_i)^2))

;;    alfavv=-((kprimez*kz+eps*sin(theta_i)*sin(theta_s))*(eps-1)-$
;;              eps*eps*(mur-1.))/((eps*cos(theta_s)+kprimez)*(eps*cos(theta_i)+kz))
 ;; modified dec 01, 2006
    alfavv=(eps-1)*(sin(theta_i)^2-eps*(1.+sin(theta_i)^2))/(eps*cos(theta_i)+sqrt(eps-sin(theta_i)^2))^2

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