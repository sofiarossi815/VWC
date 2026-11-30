"""
Genera in batch layout QGIS con 3 mappe (SSM, VWC, roughness) per ogni data.

Per ogni data presente in TUTTE e tre le cartelle raster:
  - carica i 3 PNG georiferiti
  - li assegna a "Mappa 1" (SSM), "Mappa 2" (VWC), "Mappa 3" (roughness)
  - sovrappone a tutte e tre gli stessi vettori (6B, FG) + basemap ESRI
  - copia lo stile di 6B, FG e basemap dal progetto aperto in QGIS
  - ricostruisce la legenda (6B, FG, basemap) con i layer appena caricati
  - converte le etichette HTML in testo semplice (altrimenti non vengono esportate)
  - aggiorna la data nei titoli (qualsiasi testo gg/mm/aaaa nelle etichette)
  - esporta il PNG a 300 dpi

Da eseguire nella console Python di QGIS, con aperto il progetto in cui è stato
creato il layout (serve per copiare gli stili).
Usa un progetto separato in memoria: il progetto aperto in QGIS NON viene modificato.
"""

import os
import re
import html
from datetime import datetime

from qgis.core import (
    QgsProject,
    QgsRasterLayer,
    QgsVectorLayer,
    QgsPrintLayout,
    QgsReadWriteContext,
    QgsPathResolver,
    QgsLayoutExporter,
    QgsLayoutItemLabel,
    QgsLayoutItemMap,
    QgsLayoutItemPicture,
    QgsLayoutItemLegend,
    QgsLayoutItem,
    QgsLayoutItemPage,
    QgsMapLayerLegendUtils,
    QgsFillSymbol,
    QgsSingleSymbolRenderer,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
)
from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtXml import QDomDocument


# =====================================================
# CONFIGURAZIONE
# =====================================================

BASE = "/home/rossi/mnt/hav/soil/work/data_SR"

# ID della mappa nel template -> cartella e prefisso dei file
MAPS = {
    "Mappa 1": {
        "name": "SSM",
        "dir": f"{BASE}/ApulianTav/S1_SSM_clipped_A146_png",
        "prefix": "SSM_",
    },
    "Mappa 2": {
        "name": "VWC",
        "dir": f"{BASE}/VWC/output_VWC_V11/ApulianTav/output_VWC_S1_A146_0.1_2025_merged_png",
        "prefix": "VWC_",
    },
    "Mappa 3": {
        "name": "roughness",
        "dir": f"{BASE}/VWC/roughness_V11/ApulianTav/bare_roughness_2025_S1_A146_png",
        "prefix": "rough_",
    },
}

# Template del layout
TEMPLATE_QPT = "/home/rossi/BIOGEOSAR2026/layout_video_v2.qpt"

# I percorsi delle immagini nel .qpt sono relativi (es. "../colorbar_mean.png").
# Vengono risolti rispetto alla cartella di questo file: di solito conviene
# indicare il .qgz del progetto da cui hai salvato il template.
RELATIVE_BASE_FILE = TEMPLATE_QPT

# Se qualche immagine non viene trovata, puoi forzarne il percorso qui
# (chiave = nome del file come compare nel template)
PICTURE_OVERRIDES = {
    # "colorbar_mean.png": "/home/rossi/colorbar_mean.png",
    # "color_bar_VWC.png": "/home/rossi/color_bar_VWC.png",
    # "color_bar_roughnes.png": "/home/rossi/color_bar_roughnes.png",
    # "logo-cnr.png": "/home/rossi/etc/etc/logo-cnr.png",
    # "Logo SARWATER.png": "/home/rossi/etc/etc/Logo SARWATER.png",
    # "puglia_distretto_zoom.png": "/home/rossi/BIOGEOSAR2026/puglia_distretto_zoom.png",
}

# Cartella e nome dei file di output
OUTPUT_DIR = "/home/rossi/BIOGEOSAR2026/"
OUTPUT_PREFIX = "SSM_VWC_rough_"

# Vettori sovrapposti a tutte e 3 le mappe (dall'alto verso il basso).
# Il terzo elemento è il file di stile .qml (None = stile preso da STYLE_SOURCE).
VECTORS = [
    ("6B", "/home/rossi/Shapefile Distretto 6B/6B.shp", None),
    ("FG", "/home/rossi/mnt/hav/soil/ancillary_data/mappe_catastali/ApulianTav/FG/FG.gpkg|layername=FG", None),
]

# Da dove copiare lo stile dei layer con lo stesso nome (6B, FG, ESRI Gray (dark))
# quando in VECTORS non c'è un .qml:
#   "open"                     = dal progetto aperto in QGIS (consigliato)
#   "/percorso/progetto.qgz"   = da un progetto su disco
#   None                       = nessuno
STYLE_SOURCE = "open"

# Se lo stile non si trova da nessuna parte, i poligoni vengono disegnati
# solo come contorno (niente riempimento), così non coprono i raster.
# nome layer: (colore contorno R,G,B,A, spessore in mm)
FALLBACK_OUTLINE = {
    "6B": ("0,0,0,255", "0.6"),
    "FG": ("60,60,60,255", "0.1"),
}

# Basemap ESRI Dark Gray (stessa sorgente del template; serve connessione internet)
USE_BASEMAP = True
BASEMAP_SOURCE = (
    "crs=EPSG%3A3857&format&type=xyz&url=https%3A%2F%2Fservices.arcgisonline.com"
    "%2FArcGIS%2Frest%2Fservices%2FCanvas%2FWorld_Dark_Gray_Base%2FMapServer"
    "%2Ftile%2F%7Bz%7D%2F%7By%7D%2F%7Bx%7D&zmax=20&zmin=0"
)

# Sistema di riferimento delle mappe (le estensioni del template sono in gradi)
DISPLAY_CRS = "EPSG:4326"

# False = mantiene l'estensione salvata nel template (stessa inquadratura per tutte le date)
# True  = inquadra l'estensione di ciascun raster, senza deformare i riquadri
ZOOM_TO_RASTER = False

DPI = 400

# Voci della legenda: (nome del layer, titolo mostrato in legenda), dall'alto in basso.
# I nomi devono coincidere con quelli usati in VECTORS e per la basemap.
REBUILD_LEGEND = True
LEGEND_ITEMS = [
    ("6B", "District 6B"),
    ("FG", "Cadastrial parcel borders"),
    ("ESRI Gray (dark)", "Basemap ESRI Gray (dark)"),
]

# Data nei titoli del template, es. "20/05/2025"
LABEL_DATE_RE = re.compile(r"\d{2}/\d{2}/\d{4}")
LABEL_DATE_FMT = "%d/%m/%Y"

# Le etichette "Visualizza come HTML" non vengono disegnate nell'export da script:
# le converto in testo semplice (&nbsp; -> spazio, <sup>3</sup> -> ³)
HTML_LABELS_TO_PLAIN = True

FILE_DATE_RE = re.compile(r"(\d{8})")


# =====================================================
# FUNZIONI
# =====================================================

def index_by_date(cfg):
    """Restituisce {YYYYMMDD: percorso} per i PNG della cartella."""
    out = {}
    if not os.path.isdir(cfg["dir"]):
        print(f"Cartella non trovata: {cfg['dir']}")
        return out
    for f in os.listdir(cfg["dir"]):
        if not (f.lower().endswith(".png") and f.startswith(cfg["prefix"])):
            continue
        m = FILE_DATE_RE.search(f[len(cfg["prefix"]):])
        if m:
            out[m.group(1)] = os.path.join(cfg["dir"], f)
    return out


def load_vector(name, source, qml):
    layer = QgsVectorLayer(source, name, "ogr")
    if not layer.isValid():
        raise RuntimeError(f"Vettore non valido: {source}")
    if qml:
        if os.path.exists(qml):
            layer.loadNamedStyle(qml)
        else:
            print(f"Stile non trovato ({qml}), uso lo stile di default per {name}")
    return layer


def copy_style(dst, src_project):
    """Copia lo stile dal layer con lo stesso nome nel progetto di riferimento."""
    matches = [l for l in src_project.mapLayersByName(dst.name()) if l is not dst]
    if not matches:
        print(f"Stile: layer '{dst.name()}' non trovato nel progetto sorgente")
        return False
    doc = QDomDocument("qgis")
    matches[0].exportNamedStyle(doc)
    ok, err = dst.importNamedStyle(doc)
    if ok:
        dst.triggerRepaint()
        print(f"Stile copiato: {dst.name()}")
        return True
    print(f"Stile non applicato a {dst.name()}: {err}")
    return False


def outline_only(layer):
    """Stile di riserva: solo contorno, riempimento trasparente."""
    if layer.name() not in FALLBACK_OUTLINE:
        return
    renderer = layer.renderer()
    if not (isinstance(renderer, QgsSingleSymbolRenderer)
            and isinstance(renderer.symbol(), QgsFillSymbol)):
        return
    color, width = FALLBACK_OUTLINE[layer.name()]
    renderer.setSymbol(QgsFillSymbol.createSimple({
        "color": "0,0,0,0",
        "style": "no",
        "outline_color": color,
        "outline_width": width,
        "outline_width_unit": "MM",
    }))
    layer.triggerRepaint()
    print(f"Stile di riserva (solo contorno): {layer.name()}")


def item_key(item_type, x, y):
    return (int(item_type), round(float(x), 1), round(float(y), 1))


def template_zvalues(doc):
    """Legge dal .qpt lo zValue (ordine di sovrapposizione) di ogni oggetto."""
    zmap = {}
    node = doc.documentElement().firstChildElement("LayoutItem")
    while not node.isNull():
        x, y = node.attribute("position").split(",")[:2]
        zmap[item_key(node.attribute("type"), x, y)] = float(node.attribute("zValue"))
        node = node.nextSiblingElement("LayoutItem")
    return zmap


def restore_zorder(layout, zmap, report):
    """Riapplica l'ordine di sovrapposizione salvato nel template."""
    restored, missing = 0, 0
    for it in layout.items():
        if not isinstance(it, QgsLayoutItem) or isinstance(it, QgsLayoutItemPage):
            continue
        p = it.positionWithUnits()
        key = item_key(it.type(), p.x(), p.y())
        if key in zmap:
            it.setZValue(zmap[key])
            restored += 1
        else:
            missing += 1
    if report:
        print(f"  Ordine di sovrapposizione: {restored} oggetti ripristinati, {missing} non abbinati")


def fix_pictures(layout, report):
    """Applica PICTURE_OVERRIDES e segnala le immagini non trovate."""
    for it in layout.items():
        if not isinstance(it, QgsLayoutItemPicture):
            continue
        path = it.picturePath()
        base = os.path.basename(path)
        if base in PICTURE_OVERRIDES:
            it.setPicturePath(PICTURE_OVERRIDES[base])
            path = PICTURE_OVERRIDES[base]
        if report and not path.startswith(":") and not os.path.exists(path):
            print(f"  ATTENZIONE immagine non trovata: {path}")


SUPERSCRIPT = str.maketrans("0123456789-", "°¹²³45678??")
MODE_HTML = getattr(QgsLayoutItemLabel, "ModeHtml", None)
MODE_FONT = getattr(QgsLayoutItemLabel, "ModeFont", None)
if MODE_HTML is None:
    MODE_HTML = QgsLayoutItemLabel.Mode.ModeHtml
    MODE_FONT = QgsLayoutItemLabel.Mode.ModeFont


def html_to_plain(text):
    t = text.replace("&nbsp;", " ")
    t = re.sub(r"<sup>(.*?)</sup>", lambda m: m.group(1).translate(SUPERSCRIPT), t)
    t = re.sub(r"<br\s*/?>", "\n", t)
    t = re.sub(r"<[^>]+>", "", t)
    return html.unescape(t)


def convert_html_labels(layout):
    for it in layout.items():
        if isinstance(it, QgsLayoutItemLabel) and it.mode() == MODE_HTML:
            it.setText(html_to_plain(it.text()))
            it.setMode(MODE_FONT)


def rebuild_legends(layout, layers_by_name):
    """
    La legenda del template punta agli ID dei layer del progetto originale,
    che qui non esistono: la svuoto e la ricompongo con i layer caricati.
    """
    for it in layout.items():
        if not isinstance(it, QgsLayoutItemLegend):
            continue
        it.setAutoUpdateModel(False)
        root = it.model().rootGroup()
        root.removeAllChildren()
        for name, title in LEGEND_ITEMS:
            lyr = layers_by_name.get(name)
            if lyr is None:
                print(f"  Legenda: layer '{name}' non caricato, voce saltata")
                continue
            node = root.addLayer(lyr)
            # titolo del layer e, per i layer a simbolo singolo, testo accanto al simbolo
            node.setCustomProperty("legend/title-label", title)
            QgsMapLayerLegendUtils.setLegendNodeUserLabel(node, 0, title)
            it.model().refreshLayerLegend(node)
        it.updateLegend()
        it.adjustBoxSize()


def update_label_dates(layout, date_txt):
    for it in layout.items():
        if isinstance(it, QgsLayoutItemLabel):
            old = it.text()
            new = LABEL_DATE_RE.sub(date_txt, old)
            if new != old:
                it.setText(new)


# =====================================================
# PREPARAZIONE
# =====================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Date disponibili in tutte e tre le cartelle
files = {map_id: index_by_date(cfg) for map_id, cfg in MAPS.items()}
all_dates = set().union(*[set(d) for d in files.values()])
common_dates = sorted(set.intersection(*[set(d) for d in files.values()]))

for date in sorted(all_dates - set(common_dates)):
    missing = [MAPS[m]["name"] for m in MAPS if date not in files[m]]
    print(f"Salto {date}: manca {', '.join(missing)}")

print(f"\nDate da elaborare: {len(common_dates)}")

# Progetto separato (non tocca quello aperto in QGIS)
project = QgsProject()
crs = QgsCoordinateReferenceSystem(DISPLAY_CRS)
project.setCrs(crs)

# Vettori e basemap: caricati una sola volta, riusati per tutte le date
vector_layers = [load_vector(n, s, q) for n, s, q in VECTORS]
project.addMapLayers(vector_layers)

basemap_layers = []
if USE_BASEMAP:
    basemap = QgsRasterLayer(BASEMAP_SOURCE, "ESRI Gray (dark)", "wms")
    if basemap.isValid():
        basemap_layers = [basemap]
        project.addMapLayer(basemap)
    else:
        print("Basemap non disponibile: proseguo senza")

# Stili: prima i .qml indicati in VECTORS, poi STYLE_SOURCE, infine solo contorno
layers_with_qml = {n for n, _, q in VECTORS if q and os.path.exists(q)}

style_src = None
if STYLE_SOURCE == "open":
    style_src = QgsProject.instance()
    print(f"Stili dal progetto aperto: {style_src.fileName() or '(progetto senza nome)'}")
elif STYLE_SOURCE:
    if os.path.exists(STYLE_SOURCE):
        style_src = QgsProject()
        if not style_src.read(STYLE_SOURCE):
            print(f"Impossibile leggere {STYLE_SOURCE}")
            style_src = None
    else:
        print(f"Progetto stili non trovato: {STYLE_SOURCE}")

for lyr in vector_layers + basemap_layers:
    if lyr.name() in layers_with_qml:
        continue
    copied = style_src is not None and copy_style(lyr, style_src)
    if not copied:
        outline_only(lyr)

# Template letto una sola volta
doc = QDomDocument()
with open(TEMPLATE_QPT, "r", encoding="utf-8") as fh:
    doc.setContent(fh.read())

context = QgsReadWriteContext()
context.setPathResolver(QgsPathResolver(RELATIVE_BASE_FILE))

template_z = template_zvalues(doc)


# =====================================================
# CICLO SULLE DATE
# =====================================================

for i, date in enumerate(common_dates):

    print(f"\nElaborazione {date}")
    d = datetime.strptime(date, "%Y%m%d")

    # --- raster della data ---
    rasters = {}
    for map_id, cfg in MAPS.items():
        r = QgsRasterLayer(files[map_id][date], f"{cfg['name']}_{date}")
        if not r.isValid():
            print(f"  Raster non valido: {files[map_id][date]}")
            break
        rasters[map_id] = r
    if len(rasters) != len(MAPS):
        continue
    project.addMapLayers(list(rasters.values()))

    # --- layout dal template ---
    layout = QgsPrintLayout(project)
    _, ok = layout.loadFromTemplate(doc, context)
    if not ok:
        print("  Errore nel caricamento del template")
        project.removeMapLayers([r.id() for r in rasters.values()])
        continue

    restore_zorder(layout, template_z, report=(i == 0))
    fix_pictures(layout, report=(i == 0))

    if HTML_LABELS_TO_PLAIN:
        convert_html_labels(layout)

    if REBUILD_LEGEND:
        rebuild_legends(
            layout,
            {l.name(): l for l in vector_layers + basemap_layers},
        )

    # --- assegnazione layer alle 3 mappe ---
    for map_id, raster in rasters.items():
        item = layout.itemById(map_id)
        if not isinstance(item, QgsLayoutItemMap):
            print(f"  Mappa '{map_id}' non trovata nel template")
            continue

        item.setCrs(crs)
        item.setKeepLayerSet(True)
        # ordine: primo = sopra
        item.setLayers(vector_layers + [raster] + basemap_layers)

        if ZOOM_TO_RASTER:
            extent = raster.extent()
            if raster.crs().isValid() and raster.crs() != crs:
                tr = QgsCoordinateTransform(raster.crs(), crs, project)
                extent = tr.transformBoundingBox(extent)
            # zoomToExtent non ridimensiona il riquadro (setExtent sì)
            item.zoomToExtent(extent)

        item.refresh()

    # --- data nei titoli ---
    update_label_dates(layout, d.strftime(LABEL_DATE_FMT))

    # aggiorna le etichette prima dell'export
    for it in layout.items():
        if isinstance(it, QgsLayoutItemLabel):
            it.refresh()
    QCoreApplication.processEvents()

    # --- export ---
    output_png = os.path.join(OUTPUT_DIR, f"{OUTPUT_PREFIX}{date}.png")
    settings = QgsLayoutExporter.ImageExportSettings()
    settings.dpi = DPI
    result = QgsLayoutExporter(layout).exportToImage(output_png, settings)

    if result == QgsLayoutExporter.Success:
        print(f"  Creato: {output_png}")
    else:
        print(f"  Errore export ({result})")

    # rimuove i raster di questa data, i vettori restano
    project.removeMapLayers([r.id() for r in rasters.values()])

print("\nElaborazione completata.")