Pro dielectric_alpha_mv_soil


; IMPORTANTE correzione su eps immaginaria
;freq=1.275e+9 ;;(Hz)
freq=5.4e+9

;;soil texture
sa=0.25
ca=0.45

;;soil moisture
mv_vect=fltarr(41)
for i_mv= 0, 40 do begin
  mv_vect[i_mv]=5.+i_mv
endfor

;;Incidence angle
theta=20.

;;;SELECT MODEL 
model= 'Hallikainen' ;;'Dobson' or 'Hallikainen'



T=20.
;;;;
por = 0.505 - 0.142*sa - 0.037*ca;   
fv = 1. - por; 
epss=4.7;(1.01+0.44*ross)^2-0.062;          ; solid soil permittivity
ross=(sqrt(epss + 0.062) - 1.01)/0.44           ; soil porosity (g/cm^3)
rob=fv*ross            ; 1.3 typical bulk density(g/cm^3)
print, rob
;;;;

print, 'mv_vect ',mv_vect

dim=n_elements(mv_vect)
eps_s_re=fltarr(dim)
eps_s_im=fltarr(dim)
alpha_HH=fltarr(dim)

if model eq 'Dobson' then begin
;
;;;
;This function computes soil permittivity using
; the semiempirical model described in
; [1] Dobson  - Peplinski
;  eps_soil=eps_soil_solids + eps_air +eps_water
; Inputs: volumetric moisture (mv), frequency (freq) .
; Outputs: soil dielectric constant



      mv=mv_vect/100.
      freq_soil=freq/(1.e+9)
      alphaa=0.65         ; pag. 2103 of [1] optimum for all soil types
      

   

      g1=1. + (rob/ross)*((epss^alphaa) - 1.) ;;soil solids and air contributions

      ;tw=(1./(2.*!dpi))*((1.1109e-10)-(3.824e-12)*T+(6.938e-14)*T*T-(5.096e-16)*T*T*T)
      tw=((1.1109e-10)-(3.824e-12)*T+(6.938e-14)*T*T-(5.096e-16)*T*T*T)


      f0=freq*tw;freq*2*!dpi*tw  ;;relaxation frequency of water 

      beta_real=1.2748-0.519*Sa-0.152*Ca
      beta_img=1.33797-0.603*Sa-0.166*Ca


    if freq_soil GT 1.3 then begin
        sigma_eff=-1.645+1.939*rob-2.25622*sa+1.594*ca
    endif
    if freq_soil LE 1.3 then begin
        sigma_eff=0.0467+0.22049*rob-0.4111*sa+0.6614*ca
    endif


    ew0=88.045-0.4147*T+(6.2958e-4)*T*T+(1.075e-5)*T*T*T

    g2_real=(4.9 + (ew0 - 4.9)/(1. + f0^2)  )^alphaa

    g2_img=(     (((ew0 - 4.9)*f0)/(1. + f0^2))  + (sigma_eff/(2.*!Dpi*freq*8.854d-12))*((ross - rob)/(ross*mv))       )^alphaa



eps_s_re=(g1+  ((mv)^beta_real)*( g2_real - 1.)            )^(1./alphaa)
eps_s_im=(((mv)^beta_img)*g2_img )^(1./alphaa)



         if (freq_soil LE 1.3) then begin
             eps_s_re=1.15*eps_s_re-0.68
          endif


print, 'eps_s_re ',eps_s_re
print, 'eps_s_im ',eps_s_im

endif 
if model eq  'Hallikainen' then begin

sa=sa*100
ca=ca*100
print, 'sa ',sa
print, 'ca ',ca
 xmv=mv_vect/100.
    xm = fltarr(10,10) &  xn=xm
    y = fltarr(10) &  x=y


    ;
    ;-----------------------------------------------------
    ;    read coefficients in the table
    ;-----------------------------------------------------
    ;      data ((xm(j,l), j=1,10), l=1,9) / data table
    xm = [[1.4, 2.862, -0.012, 0.001, 3.803, 0.462,-0.341, 119.006, -0.500, 0.633],$
          [4, 2.927, -0.012, -0.001, 5.505, 0.371,0.062, 114.826, -0.389, -0.547],$
          [6,1.993,0.002,0.015,38.086,-0.176,-0.633,10.720,1.256,1.522],$
          [8,1.997,0.002,0.018,25.579,-0.017,-0.412,39.793,0.723,0.941],$
          [10,2.502,-0.003,-0.003,10.101,0.221,-0.004,77.482,-0.061,-0.135],$
          [12,2.200,-0.001,0.012,26.473,0.013,-0.523,34.333,0.284,1.062],$
          [14,2.301,0.001,0.009,17.918,0.084,-0.282,50.149,0.012,0.387],$
          [16,2.237,0.002,0.009,15.505,0.076,-0.217,48.260,0.168,0.289],$
          [18,1.912,0.007,0.021,29.123,-0.190,-0.545,6.960,0.822,1.195]]
    ;
    ;      data ((xn(j,l), j=1,10), l=1,9) /
    xn = [[1.4,0.356,-0.003,-0.008,5.507,0.044,-0.002,17.753,-0.313,0.206],$
          [4,0.004,0.001,0.002,0.951,0.005, -0.010,16.759,0.192,0.290],$
          [6,-0.123,0.002,0.003,7.502,-0.058, -0.116,2.942,0.452,0.543],$
          [8,-0.201,0.003,0.003,11.266,-0.085, -0.155,0.194,0.584,0.581],$
          [10,-0.070,0.000,0.001,6.620,0.015, -0.081,21.578,0.293,0.332],$
          [12,-0.142,0.001,0.003,11.868,-0.059, -0.255,7.817,0.570,0.801],$
          [14,-0.096,0.001,0.002,8.583,-0.005, -0.153,28.707,0.297,0.357],$
          [16,-0.027,-0.001,0.003,6.179,0.074, -0.086,34.126,0.143,0.206],$
          [18,-0.071,0.000,0.003,6.938,0.029, -0.128,29.945,0.275,0.377 ]]

    fr=freq/1.0e9

    calc_eps,fr,xm,y
    calc_eps,fr,xn,x
    ;
    ;-----------------------------------------
    ;      dielectric constant vs soil moisture
    ;-----------------------------------------
    ;
    eps_s_re=(y(1)+y(2)*sa+y(3)*ca)+(y(4)+y(5)*sa+y(6)*ca)*xmv $
     +(y(7)+y(8)*sa+y(9)*ca)*xmv^2.
    ;
    eps_s_im=(x(1)+x(2)*sa+x(3)*ca)+(x(4)+x(5)*sa+x(6)*ca)*xmv $
     +(x(7)+x(8)*sa+x(9)*ca)*xmv^2.

print, 'eps_s_re ' ,eps_s_re
print, 'eps_s_im ' ,eps_s_im


endif 

;;alpha coefficients


              cs_0_ini=cos(theta*!Dtor) & sn_0_ini=sin(theta*!Dtor)
;              beta1_HH=sqrt(complex(eps_s_re,eps_s_im)-sn_0_ini^2)
;              alpha_HH=(abs(1.-complex(eps_s_re,eps_s_im))/abs((cs_0_ini+beta1_HH)^2))
;              alpha_VV= abs((1.-complex(eps_s_re,eps_s_im))*(sn_0_ini^2 - complex(eps_s_re,eps_s_im)*(1. + sn_0_ini^2))) / abs(( complex(eps_s_re,eps_s_im)*cs_0_ini + beta1_HH)^2)  
               
              beta1_HH=sqrt(eps_s_re-sn_0_ini^2)              
              alpha_HH=(abs(1.-eps_s_re)/abs((cs_0_ini+beta1_HH)^2))
               alpha_VV= abs((1.-eps_s_re)*(sn_0_ini^2 - eps_s_re*(1. + sn_0_ini^2))) / abs(( eps_s_re*cs_0_ini + beta1_HH)^2)  
print,  'alpha_HH= ' , alpha_HH
print,  'alpha_VV= ' , alpha_VV

print,  'alpha_HH2= ' , alpha_HH^2
print,  'alpha_VV2= ' , alpha_VV^2

end


  ;
    ;-----------------------------------------------------------
    ; SUBROUTINE : evaluation of eps coefficients
    ;-----------------------------------------------------------
    ;
    PRO calc_eps, fr,t,z
    ;
    z=fltarr(10)
    a1=fltarr(10) & a2=a1 & a=a1 & b=a1
    ;
    if fr LE t(0,0) THEN BEGIN
       i=1
    ENDIF ELSE BEGIN
       i=0
       WHILE fr GT t(0,i) DO BEGIN
          i=i+1
       ENDWHILE
    ENDELSE
    ;i = i-1

   
    ;
    FOR j=1,9 DO BEGIN
       a1(j)=t(j,i)-t(j,i-1)
       a2(j)=t(0,i)-t(0,i-1)
       a(j)=a1(j)/a2(j)
       b(j)=t(j,i-1)-a(j)*t(0,i-1)
       z(j)=a(j)*fr+b(j)
    ENDFOR

    END


