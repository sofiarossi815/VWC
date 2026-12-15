"""
main_VWC_V11.py  (derivato da main_VWC_V10.py, revisione del 27/11/2026)

Modifiche rispetto a V10 (riferimenti al documento Review_main_VWC_V10.docx):
- S2  volume: b = bpp_vol = bpp * BPP_VOL_RATIO al posto di 0.8 fisso (superato il 30/11: di nuovo
      B_VOLUME = 0.8 fisso, vedi "Parametri b come V10")
- S3  roughness (bare2veg, R1/R2/R3, roughness pre-vegetazione) calcolata su sigma0 e alpha2 NON smoothati;
      lo smoothing (3 frame) resta per il calcolo del VWC. alpha2 ora è allineato a VV prima dello smoothing.
- S5  output VWC: 0 dove non c'è vegetazione (t <= bare2veg, t >= veg2bare), NaN dove non valutato (niente fillna(0))
- S6  flag e conteggi su roughness non plausibili / alpha2 basso e su VWC non validi; fallback del VWC
      iniziale = mediana sui pixel con fase di volume e valori fisici (>= 0.3), con log del valore usato
- S8  mappe di transizione salvate anche in DOY; passaggio tra cicli tramite date (non indici)
- S9  ciclo 2: transizione ammessa anche nei pixel senza ciclo precedente rilevato
- S10 finestra minima di volume unica (MIN_VOLUME_WINDOW = 3) per vol2att e per la fase di volume
- S4  rilevatori di transizione a tre stati: un frame NaN è "sconosciuto" e una transizione è
      accettata solo se tutti i frame della finestra sono validi (NAN_AS_UNKNOWN = True)
- R1  log dei controlli salvato sempre (finally), anche per l'ultimo ciclo e in caso di errore
- R2  check_inputs eseguito anche nel ciclo 1 (e una sola volta per ciclo, dopo il merge)
- R4  errore esplicito se una query restituisce zero file
- R5  logging configurato (console + file per anno/traccia)
- R7  log degli errori scritto nella cartella delle mappe di roughness
- R8  M_FINE definito una sola volta

Revisione del 30/11/2026 (report di revisione di V11):
- H1  share /hav non disponibile: le cartelle su /hav sono create solo se possibile; mappe, stack,
      file delle date e log di esecuzione ricadono sulle cartelle locali (*_f), compresa la
      roughness pre-vegetazione (prima il fallback puntava di nuovo a /hav)
- H2  ciclo 2: mappa "bare2veg_no_prev_cycle" (1 = bare2veg trovato in un pixel senza ciclo 1,
      0 = con ciclo 1, -9999 = nessun bare2veg) e conteggio nel log dei controlli
- H3  nodata unico nelle mappe salvate: -9999 dichiarato, NaN scritti come -9999 (save_map)
- H4  bpp_map costante nel tempo: scelta voluta, documentata allo STEP 7
- Inversione suolo attenuato (compute_VWC_alpha2): VWC = ln(1/gamma) / (b secθ), con
      gamma = sqrt(sigma0 / (alpha2 R)) trasmissività one-way (WCM, tau = b VWC). Prima il
      denominatore era 2 b secθ (fattore 2 contato due volte, VWC dimezzato): i risultati
      precedenti con b equivalgono a quelli attuali con 2b.
- M1  mappa_roughness_flags a etichette (solo segnalazione, R e VWC invariati): 0 ok, 1 R anomala
      (|z| robusto log10 > ROUGH_Z_THRESH), 2 SSM al minimo (<= SSM_FLOOR) in t-1/t-2, 3 entrambe,
      4 R non calcolabile, -9999 senza bare2veg. Sostituisce il flag su alpha2 basso (soglia
      non significativa: alpha2 deriva da SSM, che ha minimo 0.015)
- M4  LOAD_IN_MEMORY: stack caricati in RAM dopo allineamento e smoothing (to_memory, con log di
      dimensione e tempo). Prima gli stack lazy (dask) venivano riletti da /hav a ogni .any()
- M2  VWC iniziale della fase di volume (fill_vwc_start), catena senza landuse: valore proprio a
      att->vol -> mediana locale START_WINDOW x START_WINDOW dei valori propri -> mediana di scena
      dei valori propri (solo pixel con att->vol) -> NaN (prima: fallback fisso 1.0). Soglia
      VWC_START_MIN = 0 (prima 0.3). Mappa mappa_VWC_start_source: 0 proprio, 1 mediana locale,
      2 mediana scena, 3 nessun valore (NaN), -9999 senza att->vol
- Query VH di classe (get_masking_data): nell'estensione dei cicli il flag era masked = 1, ma nel DB
      le mappe *.vh.GTC.ScattClass.img hanno masked = 2 (masked = 1 non esiste per vh): la query
      tornava vuota, lo stack VH_m restava NaN nei mesi aggiunti e run_dynamic_masking annullava
      il VWC di suolo attenuato in quei frame. Ora un solo flag MASKED_VH_CLASS = 2

Revisione del 01/12/2026:
- VHVV calcolato nello script come VH/VV (lineare) dagli stack VV e VH non mascherati, non smoothati
      e già allineati (VV <= 0 -> NaN); non si leggono più i file clipped_VHVV dal DB. Motivo: i file
      VHVV mancano in alcune date per Cologne (~31 per traccia) e non esistono per JDS. Dove esistono
      il rapporto ricalcolato è identico (diff. relativa < 1e-7, stessi NaN).
      NB: i buchi di ApulianTav (es. D124 2022-03-18) NON sono un difetto dei file VHVV: in quelle date
      l'acquisizione non copre la scena e VV/VH valgono 0 (nodata dichiarato NaN), quindi VHVV è NaN
      anche ricalcolato. Con NAN_AS_UNKNOWN = True questi frame bloccano bare2veg (frumento SARAGRI
      2022: bare2veg spostato ad agosto, VWC = 0 da marzo a giugno).
- S4 eliminato: rimossa la logica a tre stati (frame NaN "sconosciuto") da tutti i rilevatori
      (bare2veg, att2vol, veg2bare, vol2att) in utils_phentracking, insieme a NAN_AS_UNKNOWN. Si torna
      alla logica di V10/V11: NaN in VH/VV = vegetato, NaN nella maschera VH = non volume. Le date senza
      copertura (VV/VH = 0 -> NaN) non bloccano più le transizioni (es. ISAFORM A146 2021-06-28,
      SARAGRI D124 2022-03-18).
- Output salvati come _V14.
- veg2bare: il frame di veg2bare (primo frame di suolo nudo dopo la raccolta) ora è mascherato
      (t >= veg2bare -> 0) in run_dynamic_masking_after_senescence e apply_vegetation_period_mask;
      prima (t > veg2bare) riceveva un VWC di suolo attenuato su suolo nudo (es. ISAFORM A146 2021-10-02:
      VWC 5.8-6.2 con b = bpp/3). NB: gli output _V14 del 2021 e 2022 sono stati prodotti PRIMA di
      questa correzione.

Revisione _V15 (01/12/2026), rispetto ai run _V14:
- ripristinato lo smoothing S3 su VV e alpha2 per il calcolo del VWC (roughness e transizioni su dati
      non smoothati)
- veg2bare mascherato (t >= veg2bare, vedi sopra)
- roughness usata nel VWC (select_roughness): media di R(t-1) e R(t-2) se entrambe valide, altrimenti
      quella disponibile, altrimenti R(t-3); sempre valori del pixel stesso. Prima servivano entrambe:
      con le date SSM/alpha2 mancanti (es. D124 2022-02-10, SSM assente su tutta la scena) R mancava
      nel 65% dei pixel con bare2veg (D124 2022) e il VWC di suolo attenuato non era valutato (campi
      SARAGRI). Nuova mappa mappa_roughness_source (0 media t-1,t-2, 1 solo t-1, 2 solo t-2, 3 t-3,
      4 nessuna, -9999 senza bare2veg); mappa_roughness_flags calcolata sulla R usata e sull SSM delle
      date usate. (V17: aggiunta la fonte 5 = frame nudo precedente, vedi sotto.)
- Output salvati come _V15.

Revisione _V16 (01/12/2026), rispetto ai run _V15:
- att2vol con ripiego (run_dynamic_att2vol_V2, ATT2VOL_FALLBACK_NONVOL = 2): la regola standard resta
      3 frame non volume seguiti da 3 frame volume dopo bare2veg; SOLO nei pixel dove non trova nulla si
      ripete la ricerca chiedendo almeno 2 dei 3 frame precedenti non volume. Motivo: un singolo frame
      isolato classificato come volume poco prima dell'inizio vero faceva perdere la transizione per tutta
      la stagione (campo ICOS, Cologne A88 2017: att2vol nel 40% del campo; con il ripiego 84%).
      Valutazione (cicli 1 di Cologne 2017 A88/D37/D139, ApulianTav D124 2022 e A146 2021): nessun
      att2vol della regola standard modificato; +40-76% di pixel con att2vol, soprattutto maggio-agosto e
      su seminativi (ESA CCI). Aumentano anche gli att2vol invernali (dic-feb, già presenti con la regola
      standard; non spiegati da prati/grassland secondo CCI): da verificare.
      Nuova mappa mappa_att2vol_source (0 standard, 1 ripiego, -9999 nessun att2vol).
- run_dynamic_masking: nel suolo attenuato si mascherano solo i frame con classe VH = 2 (volume); la
      classe mancante (NaN: data senza copertura, nodata della mappa) conta come non volume e il valore
      resta, interpolato dallo smoothing di VV e alpha2. Prima (classe < 2) NaN annullava l intero frame:
      es. ApulianTav A146 2022-04-12 (senza copertura sui campi SARAGRI) -> VWC NaN nel ciclo 1 e 0 nel
      merged, contro un in situ di 1.1-2.1 kg/m2.
- BPP_VOL_RATIO = 1/6 nel run V16 (prima 1/3; in V17 1/5, vedi sotto), B_VOLUME = 0.8 invariato. Motivo: pomodoro ISAFORM 2021 (A146, D124),
      fase di volume in V15 al 76-83% di V11 e circa la metà dell in situ (Plant_VWC 3.2 kg/m2 a metà luglio
      e fine agosto, V15 1.5-1.6). La fase di volume scala quasi in proporzione al VWC iniziale ad att2vol,
      che è il VWC di suolo attenuato con b = bpp * BPP_VOL_RATIO (proporzionale a 1/BPP_VOL_RATIO);
      B_VOLUME conta poco (0.4 -> 1.2: +/-8%). Simulazione sul campo STR (A146): VWC iniziale x2 con
      B_VOLUME 0.8 -> 3.6 kg/m2 il 16/07 (0.6 -> 3.3). Effetti attesi: raddoppia anche il VWC di suolo
      attenuato prima di att2vol in tutti i pixel con att2vol (es. campo 2 SARAGRI) e il VWC iniziale su
      tutta la scena; invariati i pixel senza att2vol (b = bpp). Calibrazione su pochi pixel (5) di un
      campo e un anno: da verificare su SARAGRI e ICOS. La forma della curva (raddoppio nei primi 2-3
      frame dopo att2vol, poi piatta) non cambia con questi parametri.
- VWC non derivato dove il VV non è misurato: nei frame/pixel con VV mancante (date senza copertura,
      VV <= 0 -> NaN) il VWC in uscita è NaN nel periodo vegetativo (fuori resta 0, suolo nudo).
      Lo smoothing di VV/alpha2/VH e la ricorsione del volume continuano a usare i frame vicini, quindi
      lo stato del volume attraversa il buco; viene tolto solo il valore salvato in quella data.
      Sostituisce la scelta precedente (valore interpolato dallo smoothing nelle date senza copertura).
      Poi (interpolate_vwc_gaps): in questi frame, se il frame precedente e il successivo hanno un VWC
      valido, il VWC è la loro media (vicini originali, nessuna catena); altrimenti resta NaN. Gli altri
      NaN (es. roughness non calcolabile) non vengono toccati. Mappa mappa_VWC_n_interpolati (numero di
      frame interpolati per pixel) e date interpolate nel log dei controlli.
      Origine dei frame senza VV (verifica sul DB del 01/12/2026, 4743 date con VV e SSM): quando
      un acquisizione è divisa in due slice, la catena GTC (processing_sites_v3_0) a volte elabora
      solo una slice, mentre SSM, alpha2 e mappa di classe VH (catena SMOSAR) vengono dall altra:
      l SSM copre l area e il VV no (es. A146 2022-04-12: VV da T164905, 0% dei campi SARAGRI; SSM
      e alpha2 da T164930, 99%; D124 2022-03-18: VV T050408, SSM T050343). Date con >10% dell area
      SSM senza VV: ApulianTav A146 53/556, A44 54/548, D124 37/538; Cologne A15 32/477, A88 16/532,
      D139 44/540, D37 38/523 (3-10% delle date, in circa l 85% dei casi slice VV diversa dalla
      slice SSM). La slice mancante non è recuperabile a monte al momento (GTC SMOSAR non
      accessibile): da qui la scelta di interpolare il VWC.
- Output salvati come _V16.

Revisione _V17 (01/12/2026): modifiche successive al run _V16 (avviato il 01/12/2026: 2021 alle 14:33, 2022 alle 15:09; NON incluse nei suoi output).
- VWC NaN nei frame senza VV misurato e interpolazione (interpolate_vwc_gaps, mappa
      mappa_VWC_n_interpolati): descritte sopra. Nel run V16 queste date hanno ancora il valore dello
      smoothing (es. D124 2022-03-18, A146 2022-04-12).
- BPP_VOL_RATIO = 1/5 (run V16: 1/6). Compromesso tra 1/3 (pomodoro ISAFORM a circa metà dell in situ)
      e 1/6 (simulazione: 3.6 kg/m2 sul campo STR, sopra l in situ di 3.2); VWC iniziale e suolo
      attenuato nei pixel con att2vol circa x1.67 rispetto a 1/3.
- Ricerca estesa della roughness (extend_roughness, ROUGH_EXT_WINDOW_DAYS = 90): se R(t-1), R(t-2) e
      R(t-3) mancano tutte, si usa la R del frame più recente prima di t-3 con VV e alpha2 validi, nudo
      (VH/VV < SOGLIA_BARE) ed entro 90 giorni dal bare2veg (ciclo 2: non prima del veg2bare del ciclo
      precedente). Valori non smoothati del pixel; fonte 5 in mappa_roughness_source, giorni in
      mappa_roughness_giorni_estesa. Caso: SARAGRI campo 3 D124 2022 (R su 6 pixel su 30 per il buco
      SSM del 2022-01-17, 01-29, 02-10). Simulazione D124 2022 ciclo 1: pixel con R dal 64.4% al 75.6%
      dei pixel con bare2veg; R dalla 4a acquisizione prima nel 78% dei casi, mediana 54 giorni prima
      (quasi sempre il 2021-12-18); campo 3 dal 20% al 100% dei pixel, VWC 2.0-2.5 in aprile-maggio
      contro 2.1-2.7 in situ. Rispetto a R(t-1) la R presa più indietro non ha bias (rapporto mediano
      1.02) ma è dispersa per pixel (p10-p90 0.71-1.56).
- Merge dei cicli (merge_VWC_from_cycles.py): se il ciclo che ha la coltura nel pixel è NaN, il
      merged resta NaN anche se l altro ciclo vale 0 (prima 0 = suolo nudo). Prova sui dati V16 D124
      2022 (SARAGRI, 27 coppie con l in situ): r 0.41 -> 0.68, RMSE 1.21 -> 0.81, bias -0.87 -> -0.45;
      campo 3: media 0.2-0.36 -> 1.0-1.8 (pixel calcolati, 6 su 30).
      Selezione dei pixel (crop_mask): per ogni ciclo una mappa 2D, True dove il pixel è finito (0
      compreso) in almeno una data del ciclo. Dato che apply_vegetation_period_mask mette NaN in tutte
      le date dei pixel senza bare2veg e 0 prima del bare2veg e dal veg2bare, has_crop = pixel con
      bare2veg nel ciclo; un suo NaN cade nel periodo vegetativo ed è un dato mancante (R assente, buco
      VV non interpolato, inversione non valida), non assenza di coltura.
      Regole per pixel e data, con entrambi i cicli presenti:
        1. almeno un ciclo finito e != 0 -> quel valore (se entrambi: somma + conflitto nel log);
        2. NaN in un ciclo con has_crop True -> NaN, anche se l altro ciclo vale 0;
        3. altrimenti, se un ciclo vale 0 -> 0;
        4. altrimenti NaN.
      Esempi: c1=1.2, c2=0 -> 1.2; c1=NaN (has_crop1), c2=0 -> NaN; c1=NaN (no coltura), c2=0 -> 0;
      c1=0, c2=0 -> 0; entrambi NaN senza coltura -> NaN.
      Note: la maschera è per pixel e non per data (un NaN del ciclo con coltura vale come mancante in
      tutte le date, ma se l altro ciclo ha un valore vince la regola 1); il conteggio "pixel con
      coltura" nel log conta i pixel con bare2veg, non quelli con VWC > 0.
- Output salvati come _V17.
- Smoothing: per i run _V14 VV e alpha2 non erano smoothati in nessun passaggio; poi ripristinato S3
      (media mobile a 3 frame, SMOOTH_WINDOW, su VV e alpha2 per suolo attenuato, VWC iniziale e veg2bare;
      roughness e bare2veg su dati non smoothati). Media mobile a 3 frame sul VH
      nel modello di volume (SMOOTH_WINDOW_VH). run_dynamic_VWC_volume_smoothing_Taylor ora liscia solo
      la polarizzazione usata (con 'VH' il VV era lisciato ma non usato nei valori: nessun effetto).
      [Superato in V16: il valore in uscita nelle date senza VV è NaN, vedi voce V16.]
      Scelta voluta: nelle date senza copertura (VH NaN) la media mobile (min_periods=1) usa i frame
      vicini, quindi il VWC di volume ha un valore interpolato anche in quelle date, coerente con un
      VWC che varia in modo regolare e lento nel tempo.
- VV e VH <= 0 -> NaN subito dopo il caricamento (date con copertura parziale: i GTC hanno 0 e nodata
      dichiarato NaN). Prima lo 0 entrava nel suolo attenuato (ln(1/sqrt(0))) e nel volume, dove
      sigma = 0 bloccava la ricorsione del pixel da quel frame in poi. Nel log: elenco dei frame con
      copertura parziale/assente.
- Parametri b come V10 (validati con dati in situ): B_VOLUME = 0.8 solo nel modello di volume
      VH (Taylor); BPP_VOL_RATIO = 1/3 nei pixel con att2vol (suolo attenuato e VWC iniziale);
      bpp_list invariati (con la formula corretta il VWC di suolo è il doppio di V10 a parità di bpp).
      Configurazione usata nei run V13-V15: BPP_VOL_RATIO = 1/3, B_VOLUME = 0.8 (V16: 1/6; V17: 1/5).
- M4 (prestazioni): con gli stack in RAM ogni file è letto una sola volta (con gli stack lazy i
      rilevatori di transizione rileggevano i file, ~T²/2 letture invece di T). Risultati identici.

Revisione _V18 (02/12/2026): regola att2vol con condizione sui valori di VH (output _V18).
- Caso: frumento SENSAGRI D124 2018 (Frum_D18, Frum_F18, Frum_B18) con VWC 15-40 kg/m2. Nei pixel con
      att2vol il suolo attenuato usa b = bpp * BPP_VOL_RATIO (1/5) in tutti i frame; nel frumento il suolo
      attenuato dura mesi con forte attenuazione del VV (VV/alpha2 da -6 a -11 dB), quindi VWC ~5 volte
      più alto (Frum_D18: 17-32 già prima dell att2vol). Nel frumento l att2vol nasce da un salto di VH di
      +7/+10 dB in una sola data (8/5/2018, sui tre campi; scena +1 dB; coincide con un aumento della SSM),
      dopo un calo del VH da -16 a -23 dB; nel pomodoro e nella barbabietola il VH sale gradualmente.
- ATT2VOL_JUMP_MAX_DB = 5: la finestra att2vol (3 non volume + 3 volume, e ripiego) è scartata se
      VH(t) - ultimo VH valido prima di t > 5 dB (t = primo frame di volume; VH lineare non smoothato,
      stack_vh_curr); la ricerca continua sulle date successive. NaN non scarta.
- ATT2VOL_NODATA_NOT_NONVOL = True: i frame con classe ScattClass diversa da 1 (0 nodata o mancante)
      non contano come "non volume" prima di t (in V17 contava tutto ciò che non era classe 2: su
      Frum_F18 77 pixel avevano att2vol sul 26/05/2018, data con classe nodata e VH mancante).
- Simulazione sui campi di prova (script analysis_VWC/analysis_att2vol_rules.py, riproduce le mappe V17
      al 100%): pixel con att2vol V17 -> V18: pomodoro 25 -> 25 (5 spostati di 1 frame), barbabietola ICOS
      328 -> 326, frumento SENSAGRI 244 -> 122, frumento SARAGRI 17 -> 6. Frum_B18/Frum_D18 D124 2018 e
      SARAGRI D124 2022: nessun att2vol; Frum_F18 83 -> 32, Frum_E18 37 -> 15 (att2vol a fine maggio o
      giugno, dopo il salto: in quei pixel resta bpp_vol; VWC di suolo attenuato stimato ad aprile ~4.3
      contro 8.4 in V17 e 2.1 in situ).
- Varianti valutate e scartate: durata massima bare2veg -> att2vol (la barbabietola ICOS ha durate
      simili al frumento, mediana 48 giorni); "ingresso brusco annulla gli att2vol successivi" (risolve
      Frum_F18 ma toglie l att2vol al pomodoro ISAFORM D124 2022, 8 -> 3 pixel, dove il salto di +6 dB
      coincide con una pioggia).
- Flag (03/12/2026, solo segnalazione, nessun valore cambia; mappe per ciclo, indipendenti da bpp):
      mappa_n_vol_senza_att2vol = n. frame del periodo vegetativo, fuori dalla fase di volume e con VV
      misurato, con classe VH = 2 (mascherati da run_dynamic_masking: VWC NaN);
      mappa_n_alpha2_mancante = n. frame nelle stesse condizioni con alpha2 NaN (SSM nodata: suolo
      attenuato non calcolabile). Le due condizioni sono contate in modo indipendente.
      Motivo: con la regola V18 il frumento SENSAGRI D124 2018 (Frum_B18, Frum_D18) non ha att2vol e
      resta NaN dall 8/5 a metà giugno (spigatura-maturazione, in situ 2.2-2.6 kg/m2). VV e VH salgono
      insieme di ~+5 dB (scena +1 dB) con VH/VV invariato: non è scattering di volume ma minore
      attenuazione dei fusti; la SSM SMOSAR sui campi è 0 (nodata) dall 8/5 al 13/6.
      Simulazione "suolo attenuato senza maschera di classe 2 nei pixel senza att2vol" (opzione 2):
      statistiche in situ invariate (SARAGRI r 0.67, RMSE 0.82; SENSAGRI frumento r 0.55, RMSE 0.67 ->
      0.66), perché alpha2 manca e, dove c è, il 33-55% dei valori aggiunti è negativo (VV sopra il
      suolo nudo previsto). Scartata: nessuno dei due modelli descrive il frumento in quella fase.

Revisione _V19 (14/12/2026): regola att2vol "3 su 5" dopo l inizio (output _V19, test).
- Caso: barbabietola SARSense 2019 (F01, F04, F47) e larga scala Rur 2021-2025 / Tavoliere 2017-2025: nella
      barbabietola e nel pomodoro la classe volume (ScattClass 2) è frammentata, con singoli frame non
      volume dentro la fase di volume; la regola V18 (3 frame di volume consecutivi) non scatta e il VWC
      resta quello del suolo attenuato (~0 nella barbabietola 2019). Con la V18 hanno att2vol il 47% dei
      pixel di barbabietola a Rur (A88: 17-52% per anno) e il 52% del pomodoro al Tavoliere (A146 2017: 2%).
- ATT2VOL_RULE = 'V3' -> run_dynamic_att2vol_V3: frame t (primo di volume) di classe 2 e almeno
      ATT2VOL_MIN_VOL_AFTER (3) frame di volume tra i ATT2VOL_FRAMES_AFTER (5) frame t..t+4; a fine serie
      finestra troncata (almeno 3 frame disponibili). Invariati: 3 frame non volume prima (ripiego 2 su 3),
      vincolo t > bare2veg, salto di VH <= 5 dB, classe 0/mancante non conta come non volume.
      ATT2VOL_RULE = 'V2' riproduce la V18.
- Simulazione sui pixel delle carte colturali (analysis_VWC/analysis_att2vol_rule_largescale.py, accordo con
      le mappe V18 99.8%): pixel con att2vol V18 -> V19 barbabietola 47 -> 64%, grano tenero 4.3 -> 7.1%
      (Rur 2021-2025); pomodoro 52 -> 68%, cereali vernini 2.7 -> 4.1% (Tavoliere 2017-2025).
      Varianti scartate: "2 consecutivi" e "2 su 3" (grano tenero fino a 11-16%, Rur 2021 fino al 34%);
      filtro o regola condizionata sulla correlazione r(VH, VH/VV) nei 60 giorni dopo il bare2veg
      (analysis_VWC/analysis_att2vol_corr_cross.py): riduce gli att2vol nel grano ma richiede 60 giorni di
      dati e non è valutabile con la rivisita a 12 giorni (2022-2024) e su A15.
- M_FINE = 12 (fino a V18: 10): il ciclo 1 va da novembre dell anno precedente a dicembre (il ciclo 2 si
      estende di months_extend mesi, fino a giugno dell anno successivo), per rilevare nel ciclo 1 il
      veg2bare della barbabietola raccolta a ottobre-dicembre. M_FINE entra nei nomi delle mappe di
      roughness (mappa_..._{SITO}_12_cycle*.tif invece di _10_): gli script di analisi vanno adattati.
      Nel run V19 le due modifiche (3 su 5 e M_FINE) sono insieme: le differenze con la V18 non si
      attribuiscono a una sola delle due.
- Argomenti opzionali da riga di comando: SITO, ANNI=..., RONS=..., BPP=... (per i run di test).

Revisione _V20 (15/12/2026), regola att2vol 'V3' con due vincoli (analisi del run V19 sul grano SENSAGRI
2018 D124 e analysis_VWC/analysis_att2vol_fallback_largescale.py):
- ATT2VOL_BEFORE_VEG2BARE = True: l inizio att2vol deve essere prima del veg2bare dello stesso ciclo. Prima
      l unico vincolo era t > bare2veg e la ricerca arrivava alla fine dei dati del ciclo: con il ciclo 1 fino
      a dicembre il grano (Frum_E18, F18, G18) prendeva nel ciclo 1 l inizio di volume di ottobre della coltura
      successiva (già trovato correttamente nel ciclo 2), dopo il veg2bare di giugno-luglio, e quel
      riferimento cambiava il VWC di tutta la stagione (fino a 2-4 volte la V18). Lo STEP 5 (veg2bare) è
      spostato prima dello STEP 4 (att2vol): non dipende dall att2vol. Senza veg2bare nessun limite.
- ATT2VOL_FALLBACK_TM1_NONVOL = True: nel ripiego anche il frame att2vol t-1 deve essere non volume (volume
      tollerato solo in t-3 o t-2). Caso Frum_D18 (D124 2018): finestra con t = 8 maggio scartata per un
      salto di VH di +9 dB; a t = 14 maggio il ripiego accettava 26/4, 2/5 non volume e 8/5 volume e metteva
      l att2vol l 8 maggio, sul frame di volume dopo il salto (VWC fino a ~30 kg/m2, in situ 2.6).
      Simulazione (pixel dei campi, asse nov-ott, 3 su 5): campi con >= 50% di pixel con att2vol barbabietola
      63.2 -> 60.3%, grano tenero 5.1 -> 4.6%, pomodoro 69.3 -> 60.9%, cereali vernini 2.9 -> 2.5%; sui campi
      SENSAGRI 2018 D124 att2vol Frum_D18 88 -> 0%, Frum_B18 94 -> 6%, Frum_F18 70 -> 12%. La variante del
      salto misurato dall ultimo frame non volume dà a larga scala quasi nulla e, con t-1 non volume,
      coincide con questa: non usata.

Revisione _V21 (16/12/2026), regola att2vol 'V3': salto di VH a tasso e ripiego (1c) (analisi del run V20 su
ISAFORM 2022 e del ripiego sul pomodoro, simulazioni sui pixel delle colture e sui campi in situ):
- ATT2VOL_JUMP_REF_DAYS = 6, ATT2VOL_JUMP_CAP_DB = 10: la soglia del salto di VH non è più 5 dB fissi ma
      5 dB ogni 6 giorni tra il frame t e l ultimo VH valido, al massimo 10 dB (6 giorni -> 5 dB, come prima;
      12 giorni o più -> 10 dB). Caso ISAFORM 2022 D124 (pomodoro, solo S1A): +6.6 dB in 12 giorni scartato
      dalla soglia fissa e recuperato in V19 solo dal ripiego, con att2vol sul frame di volume; con il tasso
      la regola standard lo accetta con att2vol sul frame non volume precedente. Frum_D18 (+9.2 dB in 6
      giorni) resta scartato. Il tetto costa ~100-170 pixel per sito (salti > 10 dB dopo buchi lunghi).
- ATT2VOL_FALLBACK_TM1_NONVOL = False, ATT2VOL_FALLBACK_TM1_NOTVOL = True (variante (1c)): nel ripiego il
      frame t-1 non deve essere di volume (non volume o mancante, prima solo non volume) e l att2vol è l ultimo
      frame non volume tra t-1 e t-3. Con il vincolo V20 il 96% dei pixel di pomodoro tolti al ripiego aveva
      t-1 mancante, non di volume. L att2vol cade sempre su un frame osservato non volume.
      Simulazione (soglia a tasso + (1c) contro V20): campi con >= 50% di pixel con att2vol pomodoro 60.9 ->
      69.7%, barbabietola 60.3 -> 63.3%; Frum_D18 e Frum_B18 (D124 2018) restano 0% e 6%; ISAFORM 2022 D124
      10 -> 60% dei pixel con att2vol al 29/05. Aperto: grano con classe che oscilla in primavera (Frum_F18,
      att2vol al 20/05, dopo le misure in situ del 2018).

Revisione _V22 (15/12/2026), regola att2vol 'V3': torna la soglia fissa del salto di VH, resta il ripiego (1c)
(run V21 su Tavoliere D124 bpp 0.1 2017-2022 e simulazioni sui pixel delle colture e sui campi in situ):
- ATT2VOL_JUMP_REF_DAYS = None, ATT2VOL_JUMP_CAP_DB = None: soglia del salto di VH di nuovo 5 dB fissi
      (come V18-V20). La soglia a tasso della V21 accettava su SARAGRI 2022 ESU2 (frumento duro, 12 giorni,
      solo S1A) un salto di +6.5 dB a metà maggio con att2vol su 7/23 pixel e VWC fino a 7 kg/m2 (RMSE in situ
      0.78 -> 1.24): stessa ampiezza del salto del pomodoro ISAFORM 2022 all emergenza (+6.6 dB in 12 giorni),
      quindi nessuna soglia funzione del solo intervallo di giorni li separa.
- Restano ATT2VOL_FALLBACK_TM1_NOTVOL = True (variante (1c), V21) e ATT2VOL_BEFORE_VEG2BARE = True (V20,
      vincolo stagionale obbligatorio).
      Simulazione D124 Tavoliere (campi con >= 50% di pixel con att2vol, pomodoro): 2017 V20 51.6 -> V22 59.9%
      (= V21); 2022 V20 60.8 = V22 60.8% (V21 71.8%): con la rivisita a 12 giorni i salti > 5 dB del pomodoro
      restano scartati (ISAFORM 2022 D124 10% dei pixel con att2vol, come V20). Nessun att2vol su frame di
      volume; Frum_B18/D18 2018 6% e 0% come V20; SARAGRI ESU1-3 0%.
      Scartate dopo simulazione: V19 + vincolo veg2bare (att2vol sul frame di volume, Frum_B18/D18/F18 8/5) e
      salti > 5 dB ammessi solo con volume in 4 frame su 5 (att2vol al 2/5 su Frum_B18/D18 2018).
"""
import os
import re
import sys
import logging
import xarray as xr
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from scripts_VWC_2D.Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from scripts_VWC_2D.Dobson import mv2alpha_Dobs
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from datetime import datetime
import pandas as pd
from rasterio.enums import Resampling
import sqlite3
import geopandas as gpd
from py_VWC.utils.utils import *
from py_VWC.utils.utils_SQLite_quaries import *
from py_VWC.utils.utils_VWC_calc import *
from py_VWC.utils.utils_phentracking import *
from py_VWC.utils.utils_postprocess import *
from py_VWC.utils.utils_check import *
from py_VWC.utils.utils_check import _report   # i nomi con "_" non sono esportati da import *
from dateutil.relativedelta import relativedelta
import datetime
import traceback, gc, time

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Cologne"
# (V19) argomenti opzionali: python main_VWC_V11.py SITO [ANNI=2017,2019] [RONS=D37,A88] [BPP=0.12]
#       senza argomenti valgono i valori scritti sotto
_cli = sys.argv[1:]
if _cli and '=' not in _cli[0]:
    SITO = _cli[0]
_cli_kv = dict(a.split('=', 1) for a in _cli if '=' in a)

SENS = 'S1'
POL = 'VV'

if SITO == 'ApulianTav':
    RONs = [ 'A146', 'D124', 'A44']
    bpp_list = [0.1]

    ANNI = [ 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

if SITO == 'Cologne':
    RONs = [ 'D37', 'A88', 'D139', 'A15']
    RONs = ['A15']
    ANNI = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


    bpp_list = [ 0.1, 0.12, 0.14]

if SITO == 'JDS':
    RONs = [ 'D95', 'A117']
    ANNI = [ 2021, 2022, 2023, 2024, 2025]
    bpp_list = [ 0.1, 0.12, 0.14]

if 'ANNI' in _cli_kv:
    ANNI = [int(a) for a in _cli_kv['ANNI'].split(',')]
if 'RONS' in _cli_kv:
    RONs = _cli_kv['RONS'].split(',')
if 'BPP' in _cli_kv:
    bpp_list = [float(b) for b in _cli_kv['BPP'].split(',')]

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
MASKED_VH_CLASS = 2   # flag 'masked' nel DB delle mappe di classe VH (*.vh.GTC.ScattClass.img: 0 nodata, 1, 2 = volume)
if MASKED != 0:
    # VH/VV è calcolato dallo stack VV caricato con MASKED: deve essere quello non mascherato
    raise ValueError("MASKED deve essere 0: il rapporto VH/VV va calcolato da VV e VH non mascherati")

version = '_V22'
M_INIZIO = 1
M_FINE = 12     # (R8) definito una sola volta; (V19) 12 = ciclo 1 da nov anno-1 a dic anno (fino a V18: 10)

# --- PARAMETRI CICLI COLTURALI ---
max_cycles      = 2
months_extend   = 6  # mesi da aggiungere ad ogni ciclo

# --- SOGLIE (fisse) ---
SOGLIA_BARE       = 10**(-7.7/10)   # VH/VV lineare: sotto = suolo nudo
SMOOTH_WINDOW     = 3               # frame, media mobile centrata su VV e alpha2 per il calcolo del VWC (S3)
SMOOTH_WINDOW_VH  = 3               # frame, media mobile centrata sul VH del modello di volume
ROUGH_EXT_WINDOW_DAYS = 90          # ricerca estesa della roughness: giorni massimi prima del bare2veg (None = disattivata)
ATT2VOL_FALLBACK_NONVOL = 2         # ripiego att2vol: frame non volume minimi tra i 3 precedenti (None = nessun ripiego)
ATT2VOL_JUMP_MAX_DB = 5.0           # (V18) salto massimo di VH (dB) al primo frame di volume rispetto all ultimo VH valido (None = nessun controllo)
ATT2VOL_NODATA_NOT_NONVOL = True    # (V18) classe 0/mancante non conta come "non volume" nella finestra att2vol
ATT2VOL_RULE = 'V3'                 # (V19) 'V3' = run_dynamic_att2vol_V3 (3 su 5 dopo l inizio); 'V2' = regola V18 (3 consecutivi)
ATT2VOL_FRAMES_AFTER = 5            # (V19) frame guardati da t (primo frame di volume) in poi
ATT2VOL_MIN_VOL_AFTER = 3           # (V19) frame di volume minimi tra quelli guardati (t deve essere di volume)
ATT2VOL_BEFORE_VEG2BARE = True      # (V20) inizio att2vol solo prima del veg2bare dello stesso ciclo (solo regola 'V3')
ATT2VOL_FALLBACK_TM1_NONVOL = False # (V20) nel ripiego anche il frame att2vol t-1 deve essere non volume (solo regola 'V3'); V21: sostituito da TM1_NOTVOL
ATT2VOL_FALLBACK_TM1_NOTVOL = True  # (V21) nel ripiego t-1 non di volume (non volume o mancante), att2vol = ultimo frame non volume tra t-1 e t-3
ATT2VOL_JUMP_REF_DAYS = None        # (V21) soglia del salto a tasso: ATT2VOL_JUMP_MAX_DB ogni ATT2VOL_JUMP_REF_DAYS giorni (None = soglia fissa)
ATT2VOL_JUMP_CAP_DB = None          # (V21) tetto della soglia a tasso (dB); (V22) None: soglia fissa ATT2VOL_JUMP_MAX_DB
MIN_VOLUME_WINDOW = 3               # (S10) frame minimi tra att2vol e vol2att, usato in vol2att e nel merge
BPP_VOL_RATIO     = 1/5             # b nei pixel con att2vol (suolo attenuato e VWC iniziale) = bpp * BPP_VOL_RATIO (V17; run V16: 1/6; fino a V15 1/3)
B_VOLUME          = 0.8             # b del modello di volume VH (Taylor), fisso come in V10; None = bpp * BPP_VOL_RATIO
VWC_START_MIN     = 0.0             # (M2) VWC iniziale minimo accettato (per ora nessuna soglia: >0 già in get_vwc_att2vol)
START_WINDOW      = 5               # (M2) finestra (pixel) della mediana locale del VWC iniziale (5x5 = 200 m a 40 m)
START_MIN_PX      = 3               # (M2) vicini validi minimi nella finestra per usare la mediana locale
DT_INCOHERENT     = -3              # frame: att2vol - bare2veg < DT_INCOHERENT -> transizione impossibile
LOAD_IN_MEMORY    = True            # (M4) stack caricati in RAM dopo allineamento e smoothing: ogni file
                                    # letto una sola volta (con False gli stack restano lazy/dask e
                                    # vengono riletti a ogni calcolo; ApulianTav ~50 GB di picco)

# --- FLAG SULLA ROUGHNESS (M1, solo segnalazione: R e VWC non vengono modificati) ---
SSM_FLOOR         = 150             # minimo del prodotto SSM (150 = 0.015): SSM <= SSM_FLOOR in t-1/t-2 -> flag
ROUGH_Z_THRESH    = 4.0             # R anomala se |z| robusto (log10, scena) > soglia -> flag

############################################
# ---------------- LOGGING -----------------
############################################
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, force=True)
logger = logging.getLogger("main_VWC")

############################################
# ----------------- LOOP -------------------
############################################

def align_to(stack, ref, tol=pd.Timedelta("1D")):
    out = stack.reindex(time=ref.time, method="nearest", tolerance=tol)
    spatial = {d: ref[d] for d in ref.dims if d != "time"}
    return out.reindex(spatial, method="nearest")


def to_memory(stack, name):
    """(M4) Carica lo stack in RAM (se LOAD_IN_MEMORY) e ne riporta dimensione e tempo di lettura."""
    if not LOAD_IN_MEMORY:
        return stack
    t0 = time.time()
    stack = stack.load()
    logger.info(f"In memoria: {name:<10} {stack.sizes.get('time', 1):>4} frame, "
                f"{stack.nbytes / 1e9:6.2f} GB, {time.time() - t0:6.1f} s")
    return stack


def shift_map(m, offset):
    m_new = m.copy()
    valid = np.isfinite(m_new.values) & (m_new.values != -9999)
    m_new.values[valid] = m_new.values[valid] - offset
    m_new.values[valid & (m_new.values < 0)] = -9999
    return m_new


for ANNO_INIZIO in ANNI:
    logger.info(f"\n{'#'*60}\nANNO {ANNO_INIZIO}\n{'#'*60}")
    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK  = match.group(2)
        other_tracks = [re.match(r"[A-Za-z](\d+)", r).group(1) for r in RONs if r != RON]

        # --- DIRECTORY ---
        dir_rough = f'/hav/soil/work/data_SR//VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_rough_preveg = f'/hav/soil/work/data_SR//VWC/roughness{version}/{SITO}/bare_roughness_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_rough_f = f'/home/rossi/VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_rough_preveg_f = f'/home/rossi/VWC/roughness{version}/{SITO}/bare_roughness_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_vwc   = f'/hav/soil/work/data_SR//VWC/output_VWC{version}/{SITO}'
        dir_vwc_f = f'/home/rossi/VWC/output_VWC{version}/{SITO}'

        # --- FILE DI LOG (R1, R5, R7): tutti nella cartella delle mappe di roughness ---
        check_log_name = f"check_{SITO}_{ANNO_INIZIO}_{RON}{version}.log"
        run_log_name   = f"run_{SITO}_{ANNO_INIZIO}_{RON}{version}.log"
        error_log_name = f"errori_{SITO}_{ANNO_INIZIO}_{RON}{version}.log"

        reset_log()
        file_handler = None
        logger.info(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

        try:
            # (H1) cartelle locali obbligatorie; quelle su /hav solo se la share è disponibile
            # (in caso contrario le funzioni di salvataggio scrivono nelle cartelle locali)
            for d in [dir_rough_f, dir_rough_preveg_f, dir_vwc_f]:
                os.makedirs(d, exist_ok=True)
            for d in [dir_rough, dir_rough_preveg, dir_vwc]:
                try:
                    os.makedirs(d, exist_ok=True)
                except OSError as e:
                    logger.warning(f"Cartella {d} non creabile ({e}): uso le cartelle locali")

            # (H1) log di esecuzione su /hav, altrimenti in locale
            for d in (dir_rough, dir_rough_f):
                try:
                    file_handler = logging.FileHandler(os.path.join(d, run_log_name), mode="w")
                    break
                except OSError:
                    continue
            file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
            logging.getLogger().addHandler(file_handler)

            # --- PARAMETRI CICLI ---
            prev_veg2bare_dates = None   # (S8) date (datetime64 per pixel) del ciclo precedente
            prev_bare2veg_dates = None
            df_vv_curr = df_vh_curr = df_SSM_curr = df_alpha2_curr = df_vh_masked_curr = None

            for cycle_count in range(1, max_cycles + 1):
                logger.info(f"\n{'='*60}\nCICLO COLTURALE {cycle_count}/{max_cycles}\n{'='*60}")
                cycle_suffix = f"cycle{cycle_count}"

                # =============================================================
                # STEP 1: CARICAMENTO / ESTENSIONE DATI
                # =============================================================
                if cycle_count == 1:
                    query_range = f"{ANNO_INIZIO-1}-11 -> {ANNO_INIZIO}-{M_FINE:02d}"
                    # Caricamento iniziale: anno corrente + nov-dic anno precedente
                    df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(
                        DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)
                    df_alpha2 = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
                    df_vh_masked = get_masking_data(
                        DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED_VH_CLASS, SENS)

                    df_vv_prec, df_vh_prec, _, _, df_SSM_prec, _, _ = get_filtered_data(
                        DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, MASKED, SENS)
                    df_alpha2_prec = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, SENS)
                    df_vh_masked_prec = get_masking_data(
                        DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, MASKED_VH_CLASS, SENS)

                    df_vv_curr        = concat_and_dedup(df_vv_prec,        df_vv)
                    df_vh_curr        = concat_and_dedup(df_vh_prec,        df_vh)
                    df_SSM_curr       = concat_and_dedup(df_SSM_prec,       df_SSM)
                    df_alpha2_curr    = concat_and_dedup(df_alpha2_prec, df_alpha2)
                    df_vh_masked_curr = concat_and_dedup(df_vh_masked_prec, df_vh_masked)

                    # (R2) controlli sugli input anche nel ciclo 1
                    check_anno, check_m_start, check_m_end = ANNO_INIZIO, M_INIZIO, M_FINE

                else:
                    # Estensione: aggiungi i prossimi months_extend mesi
                    last_date       = pd.Timestamp(df_vv_curr['date'].max())
                    new_start       = last_date + pd.DateOffset(days=1)
                    new_end         = last_date + pd.DateOffset(months=months_extend)
                    new_year_start  = new_start.year
                    new_month_start = new_start.month
                    new_year_end    = new_end.year
                    new_month_end   = new_end.month
                    query_range = f"{new_start.strftime('%Y-%m')} -> {new_end.strftime('%Y-%m')}"

                    logger.info(f"Estensione: {query_range}")

                    if new_year_start == new_year_end:
                        df_vv_new, df_vh_new, _, _, df_SSM_new, _, _ = get_filtered_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, MASKED, SENS)
                        df_alpha2_new = get_alpha2_decorr_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, SENS)
                        df_vh_masked_new = get_masking_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, MASKED_VH_CLASS, SENS)
                    else:
                        df_vv_a, df_vh_a, _, _, df_SSM_a, _, _ = get_filtered_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, MASKED, SENS)
                        df_alpha2_a = get_alpha2_decorr_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, SENS)
                        df_vh_masked_a = get_masking_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, MASKED_VH_CLASS, SENS)

                        df_vv_b, df_vh_b, _, _, df_SSM_b, _, _ = get_filtered_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, MASKED, SENS)
                        df_alpha2_b = get_alpha2_decorr_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, SENS)
                        df_vh_masked_b = get_masking_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, MASKED_VH_CLASS, SENS)

                        df_vv_new        = concat_and_dedup(df_vv_a,        df_vv_b)
                        df_vh_new        = concat_and_dedup(df_vh_a,        df_vh_b)
                        df_SSM_new       = concat_and_dedup(df_SSM_a,       df_SSM_b)
                        df_alpha2_new    = concat_and_dedup(df_alpha2_a, df_alpha2_b)
                        df_vh_masked_new = concat_and_dedup(df_vh_masked_a, df_vh_masked_b)

                    if df_vv_new.empty:
                        logger.warning(f"Nessun nuovo dato VV per l'estensione {query_range}")

                    df_vv_curr        = concat_and_dedup(df_vv_curr,        df_vv_new)
                    df_vh_curr        = concat_and_dedup(df_vh_curr,        df_vh_new)
                    df_SSM_curr       = concat_and_dedup(df_SSM_curr,       df_SSM_new)
                    df_alpha2_curr    = concat_and_dedup(df_alpha2_curr,    df_alpha2_new)
                    df_vh_masked_curr = concat_and_dedup(df_vh_masked_curr, df_vh_masked_new)

                    # l'intervallo non è più un singolo anno: niente controllo di copertura attesa
                    check_anno, check_m_start, check_m_end = None, None, None

                # (R2) un solo controllo per ciclo, sui dataframe finali
                check_inputs({"VV": df_vv_curr, "VH": df_vh_curr, "SSM": df_SSM_curr,
                              "alpha2": df_alpha2_curr, "VH_m": df_vh_masked_curr},
                             ORBITA, TRACK, other_tracks=other_tracks, anno=check_anno,
                             m_start=check_m_start, m_end=check_m_end, strict=False)

                # Carica gli stack dai dataframe aggiornati (R4: errore esplicito se vuoti)
                ctx = f"{SITO} {ORBITA}{TRACK} {query_range}, {cycle_suffix}"
                stack_vv_raw         = load_stack_from_df(df_vv_curr,        "VV",     required=True, context=ctx)
                stack_vh_curr        = load_stack_from_df(df_vh_curr,        "VH",     required=True, context=ctx)
                stack_ssm_curr       = load_stack_from_df(df_SSM_curr,       "SSM",    required=True, context=ctx)
                stack_alpha2_raw     = load_stack_from_df(df_alpha2_curr,    "alpha2", required=True, context=ctx)
                stack_vh_masked_curr = load_stack_from_df(df_vh_masked_curr, "VH_m",   required=True, context=ctx)
                for nm, st in [("VV", stack_vv_raw), ("VH", stack_vh_curr), ("SSM", stack_ssm_curr),
                    ("alpha2", stack_alpha2_raw), ("VH_m", stack_vh_masked_curr)]:
                    check_stack(st, nm, strict=False)
                    if nm != "VV":
                        check_same_grid(st, stack_vv_raw, nm, strict=False)

                # Allineamento a VV (dati non smoothati)
                stack_vh_curr        = align_to(stack_vh_curr,        stack_vv_raw)
                check_alignment(stack_vh_curr, stack_vv_raw, "vh")
                stack_ssm_curr       = align_to(stack_ssm_curr,       stack_vv_raw)
                check_alignment(stack_ssm_curr, stack_vv_raw, "ssm")
                stack_alpha2_raw     = align_to(stack_alpha2_raw,     stack_vv_raw)
                check_alignment(stack_alpha2_raw, stack_vv_raw, "alpha2")
                stack_vh_masked_curr = align_to(stack_vh_masked_curr, stack_vv_raw)
                check_alignment(stack_vh_masked_curr, stack_vv_raw, "vh_m")

                # (M4) lettura unica dei file: da qui in poi tutti i calcoli lavorano in RAM
                stack_vv_raw         = to_memory(stack_vv_raw,         "VV")
                stack_vh_curr        = to_memory(stack_vh_curr,        "VH")
                stack_ssm_curr       = to_memory(stack_ssm_curr,       "SSM")
                stack_alpha2_raw     = to_memory(stack_alpha2_raw,     "alpha2")
                stack_vh_masked_curr = to_memory(stack_vh_masked_curr, "VH_m")

                # (ZERI) Nelle date in cui l'acquisizione non copre tutta la scena i GTC hanno VV = VH = 0
                # (nodata dichiarato NaN, quindi non mascherati in lettura). Qui diventano NaN: altrimenti
                # entrano come valori reali (suolo attenuato ln(1/sqrt(0)), roughness 0, e nel volume
                # sigma = 0 blocca la ricorsione del pixel per tutti i frame successivi). Con NaN il frame
                # viene saltato e il calcolo riprende dal frame valido successivo.
                stack_vv_raw  = stack_vv_raw.where(stack_vv_raw > 0)
                stack_vh_curr = stack_vh_curr.where(stack_vh_curr > 0)
                # (V16) frame/pixel senza VV misurato: il VWC in uscita non viene derivato (NaN nel periodo
                # vegetativo). Lo smoothing e la ricorsione del volume continuano a usare i frame vicini.
                vv_nodata = stack_vv_raw.isnull().load()
                frac_vv0 = stack_vv_raw.isnull().mean(dim=("y", "x")).values
                gap_frames = [f"{str(t)[:10]} ({f:.0%})" for t, f in zip(stack_vv_raw.time.values, frac_vv0)
                              if f > np.median(frac_vv0) + 0.05]
                _report("WARN" if gap_frames else "OK",
                        f"VV/VH <= 0 -> NaN: {len(gap_frames)} frame con copertura parziale/assente"
                        + (f": {', '.join(gap_frames)}" if gap_frames else ""))

                # (VHVV) rapporto VH/VV lineare calcolato dagli stack VV e VH non mascherati e non smoothati,
                # già allineati: sostituisce i file clipped_VHVV del DB (mancanti in alcune date per Cologne,
                # assenti per JDS). Dove i file del DB esistono il risultato è identico (diff. relativa < 1e-7,
                # stessi NaN). VV <= 0 (fuori copertura dell'acquisizione, i GTC hanno 0) -> NaN, come nel DB.
                stack_vhvv_curr = (stack_vh_curr / stack_vv_raw).where(stack_vv_raw > 0)
                stack_vhvv_curr.name = "VHVV"
                n_nan_vhvv = stack_vhvv_curr.isnull().mean(dim=("y", "x")).values
                logger.info(f"VHVV calcolato da VH/VV: frazione NaN per frame min {n_nan_vhvv.min():.3f}, "
                            f"mediana {np.median(n_nan_vhvv):.3f}, max {n_nan_vhvv.max():.3f}")

                # (S3) Smoothing solo per il calcolo del VWC (suolo attenuato, VWC iniziale, veg2bare);
                # roughness e bare2veg usano i dati *_raw. I NaN (VV/VH <= 0, alpha2 mancante) sono
                # ignorati dalla media mobile (min_periods=1): nessun bias da zeri.
                stack_vv_curr     = to_memory(smooth_time_linear(stack_vv_raw,     window=SMOOTH_WINDOW, center=True), "VV smooth")
                stack_alpha2_curr = to_memory(smooth_time_linear(stack_alpha2_raw, window=SMOOTH_WINDOW, center=True), "alpha2 sm")

                logger.info(f"Stack: {len(stack_vv_curr.time)} frame, "
                            f"da {str(stack_vv_curr.time.values[0])[:10]} a {str(stack_vv_curr.time.values[-1])[:10]}")

                # =============================================================
                # STEP 2: BARE -> VEG  (S3: su dati non smoothati)
                # =============================================================
                if cycle_count == 1:
                    bare2veg, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness_alpha2(
                        stack_vv_raw, stack_vhvv_curr, stack_alpha2_raw, df_inc,
                        SENS, POL, soglia_bare=SOGLIA_BARE)
                    pre_veg_rough_stack = run_pre_vegetation_roughness_alpha2(stack_vv_raw, stack_alpha2_raw, bare2veg)
                    no_prev_flag = None
                else:
                    # (S8) mappe del ciclo precedente riportate sugli indici dello stack attuale tramite le date
                    template = stack_vv_raw.isel(time=0, drop=True)
                    prev_veg2bare = dates_to_index_map(prev_veg2bare_dates, stack_vv_raw.time, like=template)
                    prev_bare2veg = dates_to_index_map(prev_bare2veg_dates, stack_vv_raw.time, like=template)
                    template = None   # (M4) è una vista sullo stack VV: non tenerlo in memoria

                    # (S9) ammessi anche i pixel senza ciclo precedente rilevato
                    bare2veg, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness_second_crop_alpha2(
                        stack_vv_raw, stack_vhvv_curr, stack_alpha2_raw, df_inc,
                        SENS, POL, soglia_bare=SOGLIA_BARE,
                        calib_t_harvest=prev_veg2bare, calib_t_prev_start=prev_bare2veg)
                    pre_veg_rough_stack = run_pre_vegetation_roughness_second_crop_alpha2(
                        stack_vv_raw, stack_alpha2_raw, bare2veg, prev_veg2bare, allow_no_prev=True)

                    # (H2) pixel del ciclo 2 senza ciclo 1 rilevato: lo stack del ciclo 2 contiene ancora
                    # la prima stagione, quindi il bare2veg trovato può essere la prima coltura non
                    # rilevata nel ciclo 1. Si mantengono, ma vengono segnalati per il post-processing.
                    b2v_ok_c2  = np.isfinite(bare2veg.values) & (bare2veg.values != -9999)
                    prev_ok    = np.isfinite(prev_bare2veg.values) & (prev_bare2veg.values != -9999)
                    no_prev_flag = np.full(bare2veg.shape, -9999, dtype=np.int16)
                    no_prev_flag[b2v_ok_c2 & prev_ok]  = 0
                    no_prev_flag[b2v_ok_c2 & ~prev_ok] = 1
                    n_no_prev = int(np.sum(no_prev_flag == 1))
                    msg = (f"bare2veg {cycle_suffix}: {int(b2v_ok_c2.sum())} pixel, di cui {n_no_prev} "
                           f"senza ciclo 1 rilevato (possibile prima coltura mancata nel ciclo 1)")
                    if n_no_prev:
                        first_no_prev = int(bare2veg.values[no_prev_flag == 1].min())
                        msg += f"; il primo è al frame {first_no_prev} ({str(stack_vv_raw.time.values[first_no_prev])[:10]})"
                    _report("WARN" if n_no_prev else "OK", msg)

                save_stack_as_geotiffs(pre_veg_rough_stack, output_folder=f"{dir_rough_preveg}/output_roughness_{SENS}_{ORBITA}{TRACK}_{ANNO_INIZIO}_{cycle_suffix}",
                    folder_fallback=f"{dir_rough_preveg_f}/output_roughness_{SENS}_{ORBITA}{TRACK}_{ANNO_INIZIO}_{cycle_suffix}",
                    param="roughness_preveg")

                n_valid = np.sum(np.isfinite(bare2veg.values) & (bare2veg.values != -9999))
                logger.info(f"Pixel con bare->veg: {n_valid}")
                if n_valid == 0:
                    logger.warning("Nessun pixel valido, stop.")
                    break

                # (S7) R usata nel VWC: media di R(t-1) e R(t-2) (lavorazioni del suolo concluse
                # almeno 12 giorni prima che il SAR rilevi la vegetazione). Se una delle due manca
                # (alpha2/SSM o VV mancanti in quella data) si usa l'altra, se mancano entrambe R(t-3).
                # Sempre valori del pixel stesso; la fonte è salvata in mappa_roughness_source.
                b2v_valid = np.isfinite(bare2veg.values) & (bare2veg.values != -9999)
                ssm_t1 = values_at_index(stack_ssm_curr, bare2veg, offset=0)    # t-1
                ssm_t2 = values_at_index(stack_ssm_curr, bare2veg, offset=-1)   # t-2
                ssm_t3 = values_at_index(stack_ssm_curr, bare2veg, offset=-2)   # t-3
                r_used, ssm_min_used, rough_source, rsrc_summary = select_roughness(
                    roughness_map1, roughness_map2, roughness_map3, ssm_t1, ssm_t2, ssm_t3, b2v_valid)
                # (V17) ricerca estesa: se R(t-1..t-3) mancano tutte, R del frame nudo più recente prima
                # di t-3 entro ROUGH_EXT_WINDOW_DAYS (VV e alpha2 non smoothati del pixel); fonte = 5
                rough_ext_days = np.full(r_used.shape, np.nan)
                if ROUGH_EXT_WINDOW_DAYS is not None:
                    r_ext, ssm_ext, rough_ext_days = extend_roughness(
                        stack_vv_raw, stack_alpha2_raw, stack_vhvv_curr, stack_ssm_curr, bare2veg,
                        need_mask=(rough_source == R_SRC_NONE), window_days=ROUGH_EXT_WINDOW_DAYS,
                        soglia_bare=SOGLIA_BARE, lower_idx=(prev_veg2bare if cycle_count > 1 else None))
                    got = np.isfinite(r_ext)
                    r_used[got] = r_ext[got]; ssm_min_used[got] = ssm_ext[got]; rough_source[got] = R_SRC_EXT
                    rsrc_summary["nessuna"] -= int(got.sum()); rsrc_summary["frame precedente"] = int(got.sum())
                    if got.any():
                        rsrc_summary["giorni prima (mediana)"] = int(np.nanmedian(rough_ext_days[got]))
                mean_roughness_2d = xr.DataArray(r_used, coords=roughness_map1.coords, dims=roughness_map1.dims)
                _report("WARN" if rsrc_summary["nessuna"] else "OK",
                        f"roughness usata {cycle_suffix}: " + ", ".join(f"{k}={v}" for k, v in rsrc_summary.items()))

                # (M1) flag sulla roughness usata, solo segnalazione (il VWC è calcolato comunque):
                # 0 ok, 1 R anomala, 2 SSM al minimo nelle date usate, 3 entrambe, 4 R non calcolabile,
                # -9999 senza bare2veg
                rough_flags, rough_summary = flag_roughness(
                    mean_roughness_2d, ssm_min_used, b2v_valid,
                    ssm_floor=SSM_FLOOR, z_thresh=ROUGH_Z_THRESH)
                n_flagged = rough_summary["calibrati"] - rough_summary["ok"]
                _report("WARN" if n_flagged else "OK",
                        f"roughness {cycle_suffix}: " + ", ".join(f"{k}={v}" for k, v in rough_summary.items()))

                # =============================================================
                # STEP 3: TAGLIO STACK + SALVATAGGIO DATE
                # =============================================================
                bare2veg_vals = bare2veg.values
                valid_b2v     = bare2veg_vals[np.isfinite(bare2veg_vals) & (bare2veg_vals != -9999)]
                t_min_next    = int(valid_b2v.min())
                t_cut_date    = pd.Timestamp(stack_vv_curr.time.values[t_min_next])

                logger.info(f"Taglio stack: t={t_min_next} ({t_cut_date.strftime('%Y-%m-%d')})")

                # Taglia dataframe
                df_vv_curr        = df_vv_curr[df_vv_curr['date']               >= t_cut_date].reset_index(drop=True)
                df_vh_curr        = df_vh_curr[df_vh_curr['date']               >= t_cut_date].reset_index(drop=True)
                df_SSM_curr       = df_SSM_curr[df_SSM_curr['date']             >= t_cut_date].reset_index(drop=True)
                df_alpha2_curr    = df_alpha2_curr[df_alpha2_curr['date']       >= t_cut_date].reset_index(drop=True)
                df_vh_masked_curr = df_vh_masked_curr[df_vh_masked_curr['date'] >= t_cut_date].reset_index(drop=True)

                # Taglia stack
                stack_vv_curr        = stack_vv_curr.sel(        time=stack_vv_curr.time        >= t_cut_date)
                stack_vh_curr        = stack_vh_curr.sel(        time=stack_vh_curr.time        >= t_cut_date)
                stack_alpha2_curr    = stack_alpha2_curr.sel(    time=stack_alpha2_curr.time    >= t_cut_date)
                stack_ssm_curr       = stack_ssm_curr.sel(       time=stack_ssm_curr.time       >= t_cut_date)
                stack_vhvv_curr      = stack_vhvv_curr.sel(      time=stack_vhvv_curr.time      >= t_cut_date)
                stack_vh_masked_curr = stack_vh_masked_curr.sel( time=stack_vh_masked_curr.time >= t_cut_date)
                vv_nodata            = vv_nodata.sel(            time=vv_nodata.time            >= t_cut_date)

                # (M4) gli stack non smoothati servono solo fino allo STEP 2 (roughness e flag)
                del stack_vv_raw, stack_alpha2_raw
                gc.collect()

                # Shift degli indici di bare2veg sul nuovo stack tagliato
                bare2veg = shift_map(bare2veg, t_min_next)

                logger.info(f"Stack tagliato: {len(stack_vv_curr.time)} frame rimanenti")
                times_cut = stack_vv_curr.time

                # Salvataggio date del ciclo corrente (H1: su /hav, altrimenti in locale)
                date_lines = [f"Date Sentinel - {SITO} {ANNO_INIZIO} {ORBITA}{TRACK} - {cycle_suffix}",
                              f"Stack: {str(stack_vv_curr.time.values[0])[:10]} -> {str(stack_vv_curr.time.values[-1])[:10]}",
                              f"{'='*40}",
                              f"{'Indice':>8} {'Data':>12}",
                              f"{'-'*22}"]
                date_lines += [f"{idx:>8} {str(t)[:10]:>12}" for idx, t in enumerate(stack_vv_curr.time.values)]
                date_run_name = f"date_run_{SITO}_{ANNO_INIZIO}_{ORBITA}{TRACK}_{cycle_suffix}.txt"
                for d in (dir_rough, dir_rough_f):
                    date_run_path = os.path.join(d, date_run_name)
                    try:
                        with open(date_run_path, 'w') as f_date:
                            f_date.write("\n".join(date_lines) + "\n")
                        break
                    except OSError as e:
                        logger.warning(f"Date non salvate in {d} ({e})")
                else:
                    date_run_path = None
                    logger.error(f"File delle date {date_run_name} non salvato")
                if date_run_path:
                    logger.info(f"Date salvate in: {date_run_path}")

                # =============================================================
                # STEP 5: VEG -> BARE
                # (V20) calcolato prima dell att2vol (non dipende dall att2vol), che lo usa come limite superiore
                # =============================================================
                veg2bare = run_dynamic_roughness_post_harvest_V2(
                    stack_vv_curr, stack_vhvv_curr, stack_ssm_curr, df_text, df_inc,
                    SENS, POL, calib_start_map=bare2veg, soglia_bare=SOGLIA_BARE)

                # =============================================================
                # STEP 4: ATT -> VOL
                # =============================================================
                # regola standard (3 non volume + volume dopo t) e, solo dove non trova nulla, ripiego
                # (almeno ATT2VOL_FALLBACK_NONVOL dei 3 frame precedenti non volume).
                # V2: 3 frame di volume consecutivi; V3 (V19): t di volume e almeno 3 su 5 da t
                att2vol_kw = dict(bare2veg=bare2veg, min_frames_before=3,
                                  fallback_min_nonvol=ATT2VOL_FALLBACK_NONVOL, return_source=True,
                                  stack_vh=stack_vh_curr, jump_max_db=ATT2VOL_JUMP_MAX_DB,
                                  nodata_not_nonvol=ATT2VOL_NODATA_NOT_NONVOL)
                if ATT2VOL_RULE == 'V3':
                    # (V20) inizio prima del veg2bare del ciclo; (V21) salto a tasso e ripiego con t-1 non di volume
                    att2vol, att2vol_2, att2vol_3, att2vol_source = run_dynamic_att2vol_V3(
                        stack_vh_masked_curr, frames_after=ATT2VOL_FRAMES_AFTER,
                        min_vol_after=ATT2VOL_MIN_VOL_AFTER,
                        veg2bare=(veg2bare if ATT2VOL_BEFORE_VEG2BARE else None),
                        fallback_tm1_nonvol=ATT2VOL_FALLBACK_TM1_NONVOL,
                        fallback_tm1_notvol=ATT2VOL_FALLBACK_TM1_NOTVOL,
                        jump_ref_days=ATT2VOL_JUMP_REF_DAYS, jump_cap_db=ATT2VOL_JUMP_CAP_DB, **att2vol_kw)
                elif ATT2VOL_RULE == 'V2':
                    att2vol, att2vol_2, att2vol_3, att2vol_source = run_dynamic_att2vol_V2(
                        stack_vh_masked_curr, min_frames_after=3, **att2vol_kw)
                else:
                    raise ValueError(f"ATT2VOL_RULE non gestita: {ATT2VOL_RULE}")
                _report("INFO", f"att2vol {cycle_suffix}: regola standard {int((att2vol_source == 0).sum())} px, "
                                f"ripiego {int((att2vol_source == 1).sum())} px")

                # =============================================================
                # SALVATAGGIO MAPPE DI TRANSIZIONE
                # =============================================================
                path_riferimento = df_vv_curr.iloc[0]['filepath']

                def out_path(nome):
                    return os.path.join(dir_rough, f"{nome}_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif")

                def save_map(m, path):
                    # (H3) nodata unico: -9999 dichiarato, i NaN dei float scritti come -9999
                    save_raster(m, path_riferimento, path, local_fallback_dir=dir_rough_f, fill_nan=True)

                def save_doy(m, nome):
                    # (S8) DOY relativo al 1 gennaio di ANNO_INIZIO (<=0 anno precedente, >365 anno successivo)
                    save_map(index_map_to_doy(m, times_cut, ANNO_INIZIO), out_path(f"mappa_{nome}_DOY"))

                save_map(bare2veg, out_path("mappa_bare2veg"))
                save_map(roughness_map1, out_path("mappa_roughness_t1"))
                save_map(roughness_map2, out_path("mappa_roughness_t2"))
                save_map(roughness_map3, out_path("mappa_roughness_t3"))
                save_map(mean_roughness_2d, out_path("mappa_mean_roughness_2d"))
                # (M1) etichette: 0 ok, 1 anomala, 2 SSM al minimo, 3 entrambe, 4 non calcolabile, -9999 senza bare2veg
                save_map(xr.DataArray(rough_flags, coords=roughness_map1.coords, dims=roughness_map1.dims), out_path("mappa_roughness_flags"))
                # fonte della R usata: 0 media t-1,t-2, 1 solo t-1, 2 solo t-2, 3 t-3, 4 nessuna, -9999 senza bare2veg
                save_map(xr.DataArray(rough_source, coords=roughness_map1.coords, dims=roughness_map1.dims), out_path("mappa_roughness_source"))
                # (V17) giorni tra la data della R estesa (fonte 5) e il bare2veg; -9999 negli altri pixel
                save_map(xr.DataArray(rough_ext_days.astype(np.float32), coords=roughness_map1.coords, dims=roughness_map1.dims), out_path("mappa_roughness_giorni_estesa"))
                save_map(veg2bare, out_path("mappa_veg2bare"))
                save_map(att2vol, out_path("mappa_att2vol"))
                # regola usata per att2vol: 0 standard, 1 ripiego, -9999 nessun att2vol (solo segnalazione)
                save_map(xr.DataArray(att2vol_source, coords=att2vol.coords, dims=att2vol.dims), out_path("mappa_att2vol_source"))
                save_doy(bare2veg, "bare2veg")
                save_doy(veg2bare, "veg2bare")
                save_doy(att2vol,  "att2vol")
                if no_prev_flag is not None:   # (H2) solo ciclo 2
                    save_map(xr.DataArray(no_prev_flag, coords=bare2veg.coords, dims=bare2veg.dims),
                             out_path("mappa_bare2veg_no_prev_cycle"))

                # =============================================================
                # STEP 6: FILTRO INCOERENTI + VOL -> ATT
                # =============================================================
                has_bare2veg_s      = np.isfinite(bare2veg.values) & (bare2veg.values != -9999)
                has_att2vol_s       = np.isfinite(att2vol.values)  & (att2vol.values  != -9999)
                both_s              = has_bare2veg_s & has_att2vol_s
                delta_t_all_s       = att2vol.values - bare2veg.values
                incoherent_impossible_s = both_s & (delta_t_all_s < DT_INCOHERENT)
                incoherent_plausible_s  = both_s & (delta_t_all_s < 0) & (delta_t_all_s >= DT_INCOHERENT)
                temporally_coherent_s   = both_s & (delta_t_all_s >= 0)
                temporally_incoherent_s = incoherent_plausible_s | incoherent_impossible_s
                only_att2vol_s          = has_att2vol_s & ~has_bare2veg_s

                att2vol_filtered = att2vol.copy()
                att2vol_filtered.values[incoherent_impossible_s] = -9999

                save_map(att2vol_filtered, out_path("mappa_att2vol_filtered"))
                save_doy(att2vol_filtered, "att2vol_filtered")

                # Delta t e classificazione
                delta_t_map_s = np.full_like(att2vol.values, np.nan, dtype=np.float32)
                delta_t_map_s[temporally_coherent_s]   = delta_t_all_s[temporally_coherent_s]
                delta_t_map_s[temporally_incoherent_s] = delta_t_all_s[temporally_incoherent_s]
                save_map(xr.DataArray(delta_t_map_s, coords=att2vol.coords, dims=att2vol.dims), out_path("mappa_delta_t"))

                classification_s = np.zeros_like(att2vol.values, dtype=np.int16)
                classification_s[temporally_coherent_s]   = 1
                classification_s[incoherent_impossible_s] = 2
                classification_s[incoherent_plausible_s]  = 3
                classification_s[only_att2vol_s]          = 4
                save_map(xr.DataArray(classification_s, coords=att2vol.coords, dims=att2vol.dims), out_path("mappa_classificazione"))

                # (S10) stessa finestra minima di volume usata anche nel merge (STEP 7)
                vol2att = run_dynamic_volume_atten(
                    stack_vh_masked_curr, calib_att2vol_map=att2vol_filtered,
                    min_frames_before=2, min_frames_after=2, min_volume_window=MIN_VOLUME_WINDOW)
                save_map(vol2att, out_path("mappa_vol2att"))
                save_doy(vol2att, "vol2att")

                check_transition_map(bare2veg, "bare2veg", len(times_cut))
                check_transition_map(veg2bare, "veg2bare", len(times_cut))
                check_transition_map(att2vol,  "att2vol",  len(times_cut))
                check_transition_map(vol2att,  "vol2att",  len(times_cut))

                # =============================================================
                # STEP 7: VWC PER OGNI BPP
                # =============================================================
                for bpp in bpp_list:
                    bpp_vol = bpp * BPP_VOL_RATIO
                    # (H4) scelta voluta: bpp_map è costante nel tempo. Nei pixel con fase di volume
                    # (att2vol valido) si usa bpp_vol = bpp * BPP_VOL_RATIO per TUTTI i frame, anche
                    # nella fase di suolo attenuato prima di att2vol; quindi anche il VWC di suolo
                    # attenuato e il VWC iniziale a att2vol sono calcolati con bpp_vol. Altrove bpp.
                    # Con BPP_VOL_RATIO = 1 la mappa è uniforme (bpp ovunque).
                    bpp_map = build_bpp_map(att2vol_filtered, bpp, bpp_vol)

                    vwc_stack_soil_att = run_dynamic_VWC_soil_att_alpha2(
                        stack_vv_curr, stack_alpha2_curr, df_inc,
                        bare2veg, mean_roughness_2d, bpp_map, SENS, POL)
                    vwc_stack_soil_att_masked = run_dynamic_masking(vwc_stack_soil_att, stack_vh_masked_curr)

                    vwc_start_t1, vwc_start_t2, vwc_start_t3, \
                    vwc_t1_source, vwc_t2_source, vwc_t3_source = get_vwc_att2vol(
                        stack_vh_masked_curr, vwc_stack_soil_att,
                        att2vol_filtered, att2vol_2, att2vol_3)

                    # (M2) VWC iniziale: proprio -> mediana locale -> mediana di scena (pixel con att->vol) -> NaN
                    mask_calib = np.isfinite(att2vol_filtered.values) & (att2vol_filtered.values != -9999)
                    vwc_init, start_src, start_summary = fill_vwc_start(
                        vwc_start_t1.values, mask_calib, min_val=VWC_START_MIN,
                        window=START_WINDOW, min_px=START_MIN_PX)
                    n_none = start_summary["nessuno (NaN)"]
                    _report("WARN" if n_none else "INFO",
                            f"VWC start bpp={bpp} {cycle_suffix}: {start_summary['att2vol']} pixel con att2vol -> " +
                            ", ".join(f"{k} {start_summary[k]}" for k in
                                      ["proprio", "mediana locale", "mediana scena", "nessuno (NaN)"]) +
                            f" (mediana scena = {start_summary['mediana_scena']:.3f})")
                    vwc_start_combined = xr.DataArray(
                        vwc_init, coords=vwc_start_t1.coords, dims=vwc_start_t1.dims, name="VWC_start")
                    vwc_start_source = xr.DataArray(
                        start_src, coords=vwc_start_t1.coords, dims=vwc_start_t1.dims, name="VWC_start_source")

                    # b del modello di volume: B_VOLUME (0.8 come V10, validato con dati in situ); se None bpp_vol
                    b_volume = B_VOLUME if B_VOLUME is not None else bpp_vol
                    vwc_stack_volume = run_dynamic_VWC_volume_smoothing_Taylor(stack_vv_curr, stack_vh_curr,
                        df_inc, att2vol_filtered, vwc_start_combined,
                        b_volume, 'VH', smooth_window=SMOOTH_WINDOW_VH)

                    time_idx = xr.DataArray(
                        np.arange(len(vwc_stack_soil_att_masked.time)),
                        dims=["time"], coords={"time": vwc_stack_soil_att_masked.time}
                    ).broadcast_like(vwc_stack_soil_att_masked)

                    vol_start         = att2vol_filtered.reindex_like(vwc_stack_soil_att_masked, method="nearest")
                    vol_end           = vol2att.reindex_like(vwc_stack_soil_att_masked,          method="nearest")
                    window_duration_b = (vol2att - att2vol_filtered).reindex_like(
                        vwc_stack_soil_att_masked, method="nearest")

                    in_volume_phase = (
                        (time_idx > vol_start) & vol_start.notnull() & (vol_start != -9999) &
                        ((time_idx < vol_end) | vol_end.isnull()) &
                        ((window_duration_b >= MIN_VOLUME_WINDOW) | vol_end.isnull())
                    )

                    vwc_stack_joined = xr.where(
                        in_volume_phase, vwc_stack_volume, vwc_stack_soil_att_masked
                    ).assign_coords(vwc_stack_soil_att_masked.coords).rename("VWC")

                    # (V18, flag) solo segnalazione, i valori non cambiano: frame del periodo vegetativo
                    # fuori dalla fase di volume, con VV misurato, in cui il suolo attenuato resta NaN
                    # perché la classe VH è 2 (volume senza att2vol) o perché alpha2 manca (SSM nodata).
                    # Non dipendono da bpp: calcolati e salvati una volta per ciclo.
                    if bpp == bpp_list[0]:
                        n_vol_noa2v, n_alpha2_nan, nv_frame, na_frame = count_soil_att_gaps(
                            stack_vh_masked_curr, stack_alpha2_curr,
                            vv_nodata.reindex_like(vwc_stack_joined, fill_value=False),
                            in_volume_phase, bare2veg, veg2bare)
                        times_f = vwc_stack_joined.time.values
                        _report("INFO",
                                f"Flag suolo attenuato NaN {cycle_suffix}: classe volume senza att2vol in "
                                f"{int((n_vol_noa2v > 0).sum())} px, alpha2 mancante in "
                                f"{int((n_alpha2_nan > 0).sum())} px. Date con più pixel (volume): " +
                                (", ".join(f"{str(times_f[k])[:10]} ({int(nv_frame[k])})"
                                           for k in np.argsort(nv_frame)[::-1][:5] if nv_frame[k]) or "nessuna"))
                        save_map(xr.DataArray(n_vol_noa2v, coords=bare2veg.coords, dims=bare2veg.dims),
                                 os.path.join(dir_rough, f"mappa_n_vol_senza_att2vol_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))
                        save_map(xr.DataArray(n_alpha2_nan, coords=bare2veg.coords, dims=bare2veg.dims),
                                 os.path.join(dir_rough, f"mappa_n_alpha2_mancante_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))

                    vwc_stack_joined_sen_mask = run_dynamic_masking_after_senescence(
                        stack_vv_curr, vwc_stack_joined, veg2bare)
                    # (V16) nessun VWC derivato dove il VV non è misurato (date senza copertura): NaN.
                    # Fuori dal periodo vegetativo apply_vegetation_period_mask rimette 0 (suolo nudo).
                    vwc_stack_joined_sen_mask = vwc_stack_joined_sen_mask.where(
                        ~vv_nodata.reindex_like(vwc_stack_joined_sen_mask, fill_value=False))
                    # (S5) 0 = assenza di vegetazione, NaN = non valutato (sostituisce fillna(0))
                    vwc_stack_joined_sen_mask = apply_vegetation_period_mask(
                        vwc_stack_joined_sen_mask, bare2veg, veg2bare)

                    # (V16) frame senza VV misurato nel periodo vegetativo: VWC = media del frame
                    # precedente e del successivo (se entrambi validi); traccia in mappa_VWC_n_interpolati
                    vwc_stack_joined_sen_mask, n_interp_pix, n_interp_frame = interpolate_vwc_gaps(
                        vwc_stack_joined_sen_mask, vv_nodata)
                    times_i = vwc_stack_joined_sen_mask.time.values
                    _report("INFO", f"VWC interpolati bpp={bpp} {cycle_suffix}: " +
                            (", ".join(f"{str(times_i[k])[:10]} ({n} px)" for k, n in enumerate(n_interp_frame) if n) or "nessuno"))

                    # (S6) conteggio VWC non validi (negativi = tau > 1, infiniti)
                    vwc_invalid_count = check_vwc_validity(
                        vwc_stack_joined_sen_mask, name=f"VWC bpp={bpp} {cycle_suffix}")

                    save_stack_as_geotiffs(
                        vwc_stack_joined_sen_mask,
                        output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_{cycle_suffix}",
                        folder_fallback=f"{dir_vwc_f}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_{cycle_suffix}",
                        param="VWC_joinsen")

                    # Salvataggio mappe VWC dipendenti da bpp
                    save_map(vwc_start_t1, os.path.join(dir_rough, f"mappa_start_VWC_t1_{SITO}_{str(M_FINE)}_bpp_{bpp}_{cycle_suffix}.tif"))
                    save_map(vwc_start_combined, os.path.join(dir_rough, f"mappa_VWC_start_combined_{SITO}_{str(M_FINE)}_bpp_{bpp}_{cycle_suffix}.tif"))
                    save_map(vwc_start_source, os.path.join(dir_rough, f"mappa_VWC_start_source_{SITO}_{str(M_FINE)}_bpp_{bpp}_{cycle_suffix}.tif"))
                    save_map(xr.DataArray(vwc_invalid_count, coords=bare2veg.coords, dims=bare2veg.dims), os.path.join(dir_rough, f"mappa_VWC_invalid_count_{SITO}_{str(M_FINE)}_bpp_{bpp}_{cycle_suffix}.tif"))
                    save_map(xr.DataArray(n_interp_pix, coords=bare2veg.coords, dims=bare2veg.dims), os.path.join(dir_rough, f"mappa_VWC_n_interpolati_{SITO}_{str(M_FINE)}_bpp_{bpp}_{cycle_suffix}.tif"))

                # =============================================================
                # STEP 8: PREPARA IL CICLO SUCCESSIVO (via date, S8)
                # =============================================================
                if cycle_count == max_cycles:
                    logger.info(f"Raggiunto max_cycles={max_cycles}, stop.")
                    break

                prev_veg2bare_dates = index_map_to_dates(veg2bare, times_cut)
                prev_bare2veg_dates = index_map_to_dates(bare2veg, times_cut)
                logger.info(f"Mappe del ciclo {cycle_count} salvate come date per il ciclo {cycle_count + 1}")

        except Exception as e:
            logger.exception(f"[ERRORE] {ANNO_INIZIO} {RON}: {e}")
            _report("ERRORE", f"{ANNO_INIZIO} {RON}: esecuzione interrotta: {e}")
            # (R7) log degli errori nella cartella delle mappe di roughness (fallback locale)
            for d in (dir_rough, dir_rough_f):
                try:
                    os.makedirs(d, exist_ok=True)
                    with open(os.path.join(d, error_log_name), "a") as flog:
                        flog.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {ANNO_INIZIO} {RON}: {e}\n")
                        flog.write(traceback.format_exc() + "\n")
                    break
                except OSError:
                    continue
            continue
        finally:
            # (R1) log dei controlli salvato sempre: tutti i cicli, anche in caso di stop o errore
            for d in (dir_rough, dir_rough_f):
                try:
                    save_log(os.path.join(d, check_log_name))
                    break
                except OSError:
                    continue
            if file_handler is not None:
                logging.getLogger().removeHandler(file_handler)
                file_handler.close()
            gc.collect()
