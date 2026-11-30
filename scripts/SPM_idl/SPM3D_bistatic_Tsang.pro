pro SPM3D_bistatic_Tsang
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

    freq_Ghz=double(2.)  ;5.3
    mur=double(1.)
    reps=double( 8.7)
    ieps=double(-2.8)
    lcorr=double(6.)
    eps=dcomplex(reps,ieps)
    sig=double(0.4)
    aut_c=0  ;0 (gaussian) or 1 (exponential)

    theta_i=-60.
    theta_s=-89.+indgen(179)
    nn_back=where(theta_s eq theta_i)

    theta_i=double(theta_i*!DTOR)
    theta_s=double(theta_s*!DTOR)

;;  working parameters
    c_light=double(30.)        ;; light speed
    lambda=double(c_light/freq_GHz)
    k=double(!Dpi*2./lambda)

    kx= k*sin(theta_i)
    kz= k*cos(theta_i)
    ksx=-k*sin(theta_s)
    ksz= k*cos(theta_s)

    ;window,2,xsize=1200,ysize=600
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

    scatt_HH=(2.)*(k^2)*((sig*cos(theta_s))^2)*(abs(alfaHH)^2)*wexp
    scatt_VV=(2.)*(k^2)*((sig*cos(theta_s))^2)*(abs(alfaVV)^2)*wexp

    scatt_HH=10.*alog10(scatt_HH)
    scatt_VV=10.*alog10(scatt_VV)

    print,'back. sigma HH=',scatt_HH(nn_back),round(theta_s(nn_back)*180./!pi)
    print,'back. sigma VV=',scatt_VV(nn_back),round(theta_s(nn_back)*180./!pi)

    !y.style=1
    !x.style=1
    theta_s=-89.+indgen(179)
    ;plot,/nodata,[-60,60],[5,-30]
    oplot,theta_s,scatt_HH,linestyle=3,thick=2,color=green ;yellow ;green  ;psym=2,symsize=1.
    oplot,theta_s,scatt_VV,linestyle=6,thick=2,color=yellow  ;psym=4,symsize=1.

    end

    function calc_alfaHH,theta_i,theta_s,k,eps,mur
    ;;sempre  cos(phi_s)=!pi
    cs=double(-1.)   ;; cos(phi)

    kz   =k*cos(theta_s)
    kx   =k*sin(theta_s)*cs
    krho =k*sin(theta_s)

    kzi  =k*cos(theta_i)
    kxi  =k*sin(theta_i)
    krhoi=sin(theta_i)

    k1   =dcomplex(k*sqrt(mur*eps))
    k1z  =sqrt(k1^2-(k*sin(theta_s))^2)
    k1zi =sqrt(k1^2-(k*sin(theta_i))^2)

    CapitalK=double(-1.)  ;(kx*kxi)/(krho*krhoi)

    alfahh=(2.*CapitalK*kzi*(k1^2-k^2))/((k1z+kz)*(k1zi+kzi))

    ;alfahh=(2.*CapitalK*kzi*(k1z-kz))/(k1zi+kzi)
    ;alfahh=(alfahh*(k1^2-k^2))/(k1z^2-kz^2)

    return,alfahh
    end

    function calc_alfaVV,theta_i,theta_s,k,eps,mur
    ;;sempre  cos(phi_s)=!pi
    cs=double(-1.)   ;; cos(phi)

    kz   =k*cos(theta_s)
    kx   =k*sin(theta_s)*cs
    krho =k*(sin(theta_s))

    kzi  =k*cos(theta_i)
    kxi  =k*sin(theta_i)
    krhoi=k*(sin(theta_i))

    k1   =dcomplex(k*sqrt(mur*eps))
    k1z  =sqrt(k1^2-(k*sin(theta_s))^2)
    k1zi =sqrt(k1^2-(k*sin(theta_i))^2)

    ;CapitalK=double(-1.)  ;(kx*kxi)/(krho*krhoi)
    ;alfavv=(2.*kzi*(k1^2)*(k1^2-k^2))/((k1z*k^2+kz*k1^2)*(k1zi*k^2+kzi*k1^2))
    ;alfavv=alfavv*(krho*krhoi-CapitalK*k1z*k1zi*(k^2)/k1^2)

    alfavv=((k1^2-k^2)*2.*kzi*k^2)/((kz*k1^2+k1z*k^2)*(kzi*k1^2+k1zi*k^2))
    alfavv=alfavv*(-k1z*k1zi*cs+krho*krhoi*eps*mur)  ;k1^2/k^2)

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