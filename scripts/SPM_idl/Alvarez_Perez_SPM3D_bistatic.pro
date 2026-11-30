pro Alvarez_Perez_SPM3D_bistatic
;; SPM recovered by IEM2M :   bistatic scattering VV polarization, due to single scattering contribution,
;;                            in the plane of incidence, ref. Alvarez-Perez, 2001, p.307-329
;; version for 2D surfaces

;; List of input quantities
    ;; frequency                                         : freq_Ghz
    ;; (magnetic) permeability (i.e. mur=1)              :  mur
    ;; (electric) permittivity (complex)                 : eps=reps +j ieps
    ;; incidence angle                                   : theta_i
    ;; flag selecting the ACF (Gaussian=0, exponential=1): aut_c
    ;; corrletion length                                 : lcorr
    ;; height rms                                        : sig

;; read input from iem1D_input.dat
;;  openr,1,'iem1D_input.dat'

    freq_Ghz=4.5 ;5.3
     c_light=double(30.)        ;; light speed
    lambda=double(c_light/freq_GHz)
    k=double(!Dpi*2./lambda)

    mur=1.
    reps=double( 10.5)
    ieps=double(-.8)
;;  Attention
   ; reps=double( 10.^6)
   ; ieps=double( 0.)
    eps=dcomplex(reps,ieps)

    lcorr=double(1.5) ;*lambda)
    sig=double(0.25) ;*lambda)
    aut_c=0  ;0 (gaussian) or 1 (exponential)

    theta_i=-50.
    theta_s=-89.+indgen(179)
    nn_back=where(theta_s eq theta_i)

    theta_i=double(theta_i*!DTOR)
    theta_s=double(theta_s*!DTOR)
;;  working parameters


    kx= k*sin(theta_i)
    kz= k*cos(theta_i)
    ksx=-k*sin(theta_s)
    ksz= k*cos(theta_s)

    ; parameter

    n_loop=1
    n_init=1

    window,1,xsize=1200,ysize=600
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

       for nn=n_init-1,n_loop-1  do begin
       n=nn+1

       Invv=calc_Invv(theta_i,theta_s,k,eps,mur,sig,n)


            if (aut_c eq 0) then begin
               kdx=ksx-kx
               wexp=gauss_pow_spect(lcorr,n,kdx)
            end else if (aut_c eq 1) then begin
               kdx=ksx-kx
                wexp=exp_pow_spect(lcorr,n,kdx)
            end

            if (nn eq 0) then begin
               scatt_VV=(sig^(2.*n))*(abs(Invv)^2)*wexp/factorial(n)
            end else if (nn gt 0) then begin
          scatt_VV=scatt_VV+(sig^(2.*n))*(abs(Invv)^2)*wexp/factorial(n)
         end

       endfor

    ;; 3D scattering coefficient

    scatt_VV=(k*k/2.)*exp(-(sig^2)*(kz^2+ksz^2))*scatt_VV

    scatt_VV=10.*alog10(scatt_VV)

    print,'back. sigma VV=',scatt_VV(nn_back),round(theta_s(nn_back)*180./!pi)

    !y.style=1
    !x.style=1
    theta_s=-89.+indgen(179)

    max_sigma=max([scatt_VV])
    min_sigma=min([scatt_VV])
    plot,/nodata,[-90,90],[max_sigma+10,min_sigma-10]
    oplot,theta_s,scatt_VV,linestyle=4,thick=2,color=blue  ;psym=4,symsize=1.

    end

    function calc_Invv,theta_i,theta_s,k,eps,mur,sig,n

       cs =cos(theta_i)
       s  =sin(theta_i)

       css=cos(theta_s)
       ss =sin(theta_s)

       sf = double(0.)
       csf=-double(1.)

       kx = k*s
       kz = k*cs

       ksx=-k*ss
       ksz= k*css

       sq= dcomplex(sqrt(mur*eps-s*s))
       sqs=dcomplex(sqrt(mur*eps-ss*ss))

       c1 =(csf-s*ss)/(sq*css)
       c1s=(csf-s*ss)/(sqs*cs)

       c2 =s*(ss-s*csf)/css
       c2s=ss*(s-ss*csf)/cs


       Rprl_theta_i=(eps*cs-sq)/(eps*cs+sq)
       Rprl_theta_s=(eps*css-sqs)/(eps*css+sqs)


       invv=k*((eps-1.)*((1.+Rprl_theta_i)*(1.+Rprl_theta_s)*s*ss/eps-$
                         (1.-Rprl_theta_i)*(1.-Rprl_theta_s)*csf*cs*css)+$
               (mur-1.)*((1.+Rprl_theta_i)*(1.+Rprl_theta_s)*csf))



    return,invv
    end

    function exp_pow_spect,lcorr,n,kdx

     n=float(n)

    ;; 3D
    wexp=double((lcorr/n)*(lcorr/n)*(1.+(kdx*lcorr/n)* $
         (kdx*lcorr/n))^(-1.5))

    return, wexp
    end

    function gauss_pow_spect,lcorr,n,kdx

    n=float(n)

    ;; 3D
    wexp=double(lcorr*lcorr*exp(-(kdx*lcorr)* $
         (kdx*lcorr)/(4.*n))/(2.*n))

    return,wexp
    end

