import os
import re
from datetime import datetime
import geopandas as gpd
import pandas as pd
import fiona
import rasterio
from rasterio import features
import numpy as np
from shapely.validation import make_valid
from rasterstats import zonal_stats
from rasterio.enums import ColorInterp
from rasterio.features import rasterize
import matplotlib.pyplot as plt

############################################
# -------------- FUNCTIONS ----------------
############################################

def rasterize_func(gdf,output_raster_path,feature,transform,raster_crs,out_shape):
    shapes = [(geom, value) for geom, value in zip(gdf.geometry, gdf[f'{feature}'])]

    rasterized = rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype='int32'
    )

    # Save output raster
    with rasterio.open(
        output_raster_path,
        'w',
        driver='GTiff',
        height=out_shape[0],
        width=out_shape[1],
        count=1,
        dtype='int32',
        crs=raster_crs,
        transform=transform
    ) as dst:
        dst.write(rasterized, 1)


############################################
# -------------- PARAMETERS ----------------
############################################

crop_map_de_en = {
    'Grünland (Dauergrünland)': 'Permanent grassland',
    'AL aus Erzeugung genommen': 'Arable land taken out of production',
    'Winterweichweizen': 'Winter soft wheat',
    'Zuckerrüben': 'Sugar beet',
    'Gartenbohne': 'Green bean / French bean',
    'Kartoffeln': 'Potatoes',
    'Winter-Dinkel': 'Winter spelt',
    'Möhre (auch Futtermöhre)': 'Carrots (incl. fodder carrots)',
    'Acker-/Puff-/Pferdebohne': 'Field bean / Broad bean / Horse bean',
    'Wintergerste': 'Winter barley',
    'Brache (Blühmischungen)': 'Fallow (flower mixtures)',
    'Silomais (als Hauptfutter)': 'Silage maize (as main fodder)',
    'Mais (ohne Zucker-/Silomais)': 'Maize (excl. sweet corn/silage maize)',
    'Blühstreifen (nur AUM)': 'Flower strips (only AUM)',
    'Brache mit Honigpflanzen mehrj': 'Fallow with honey plants (perennial)',
    'Erbsen zur Körnergewinnung': 'Peas for grain production',
    'Zwiebeln/Lauch': 'Onions / Leeks',
    'Streuobst mit DGL-Nutzung': 'Meadow orchards with permanent grassland use',
    'Brache mit Honigpflanzen': 'Fallow with honey plants',
    'Baumschulen (ohne Beerenobst)': 'Nurseries (excl. berries)',
    'Winterraps': 'Winter oilseed rape',
    'Ackergras': 'Arable grass',
    'Mischkulturen Saatgutmischung': 'Mixed crops seed mixture',
    'Dicke Bohne': 'Broad bean',
    'Brachefläche Vertragsnaturs.': 'Fallow land (contractual nature conservation)',
    'Gemüseerbse': 'Green pea',
    'Zuckermais': 'Sweet corn',
    'Sojabohnen': 'Soybeans',
    'Wintertriticale': 'Winter triticale',
    'Luzerne': 'Alfalfa / Lucerne',
    'Winterroggen': 'Winter rye',
    'Gemenge Leguminosen / Getreide': 'Mixed legumes / cereals',
    'Sommerweichweizen': 'Spring soft wheat',
    'Naturschutz (1307/2013-32-2bi)': 'Nature conservation (1307/2013-32-2bi)',
    'Spargel': 'Asparagus',
    'Winterhafer': 'Winter oats',
    'Kernobst z.B. Äpfel, Birnen': 'Pome fruit e.g., apples, pears',
    'Steinobst': 'Stone fruit',
    'Sommergerste': 'Spring barley',
    'Mischkulturen in Reihenanbau': 'Mixed crops in row cultivation',
    'Sommerhafer': 'Spring oats',
    'Höhere Gewalt (Zuweisung)': 'Force majeure (allocation)',
    'Sommerhartweizen/Durum': 'Spring durum wheat',
    'Tagetes': 'Marigold (Tagetes)',
    'Erdbeeren': 'Strawberries',
    'Gemüsekohl (auch Zierkohl)': 'Cabbages (incl. ornamental cabbage)',
    'Salat (Garten, Lollo Rosso.)': 'Lettuce (Garden, Lollo Rosso)',
    'Gartenkürbis (Zucchini, Zier.)': 'Pumpkin/Squash (Zucchini, ornamental)',
    'Kleegras': 'Clover grass',
    'Chinaschilf/Miscanthus': 'Miscanthus / Elephant grass',
    'Sellerie (Knoll/Bleich/Stang)': 'Celery / Celeriac',
    'Riesenkürbis (auch Hokkaido)': 'Giant pumpkin (incl. Hokkaido)',
    'Silphium (Durchwachs., Becher)': 'Cup plant (Silphium perfoliatum)',
    'Rollrasen': 'Turf / Sod',
    'Lupinen': 'Lupins',
    'verschiedene Klee Sorten': 'Various clover varieties',
    'DGL aus Erzeugung genommen': 'Permanent grassland out of production',
    'Wildacker auf lw. Fläche': 'Game cover crop on agricultural land',
    'Vertragsnaturs. ohne DZ': 'Contractual nature conservation without direct payments',
    'etablierte lokale Praktiken': 'Established local practices',
    'Beerenobst': 'Berries / Soft fruit',
    'Wintermenggetreide': 'Winter mixed cereals',
    'Zichorien/Wegwarten': 'Chicory',
    'Futterrübe/Runkelrübe': 'Fodder beet',
    'Anethum (Dill, Gurkenkraut)': 'Dill / Borage',
    'Winterhartweizen/Durum': 'Winter durum wheat',
    'Petroselinum (Petersilie)': 'Parsley',
    'Sommerraps': 'Spring oilseed rape',
    'Luzerne-Gras-Gemisch': 'Alfalfa-grass mixture',
    'Weißer Senf': 'White mustard',
    'Versuchsflächen (nur DZ-fähig)': 'Trial plots (only eligible for direct payments)',
    'Uferrandstrfprog. (AL nur AUM)': 'Riparian buffer strip program (Arable land only AUM)',
    'Weihnachtsbäume': 'Christmas trees',
    'Feldsalate (auch Rapunzel)': "Lamb's lettuce / Corn salad",
    'Hanf': 'Hemp',
    'Rhabarber': 'Rhubarb',
    'Tulpen (Garten-Tulpe)': 'Tulips',
    'ÖVF-Streifen AL': 'EFA (Ecological Focus Area) strips on Arable Land',
    'Spinat': 'Spinach',
    'Hornklee, Hornschotenklee': "Bird's-foot trefoil",
    'Sonstige Dauerkulturen': 'Other permanent crops',
    'Gartenrettiche': 'Radishes',
    'Mangold, Rote Beete/Rote Rübe': 'Chard, Beetroot',
    'Grassamenvermehrung': 'Grass seed multiplication',
    'Astern (Sommeraster)': 'Asters (Summer aster)',
    'Phacelia': 'Phacelia',
    'Sonnenblumen': 'Sunflowers',
    'Kamillen (Echte Kamille)': 'Chamomile (German chamomile)',
    'Klee-Luzerne-Gemisch': 'Clover-alfalfa mixture',
    'Sommertriticale': 'Spring triticale',
    'Fenchel (Gemüse/Körner)': 'Fennel (Vegetable/Seed)',
    'Niederwald mit Kurzumtrieb': 'Short rotation coppice',
    'Lein (Flachs, Leinsamen)': 'Flax / Linseed',
    'Sommerrübsen (auch Rübsamen)': 'Spring turnip rape',
    'Pastinaken': 'Parsnips',
    'Minzen (Pfefferm., Grüne M.)': 'Mints (Peppermint, Spearmint)',
    'Gemenge Erbsen/Bohnen': 'Mixed peas/beans',
    'Thymian (auch Gartenthymian)': 'Thyme',
    'Sommer-Dinkel': 'Spring spelt',
    'Buchweizen': 'Buckwheat',
    'Sommermenggetreide': 'Spring mixed cereals',
    'Senfrauke (Garten-S., Rucola)': 'Rocket / Arugula',
    'Forstflächen': 'Forest areas',
    'Nelken (Bartn., Land/Edel)': 'Carnations / Pinks',
    'Artischocke': 'Artichoke',
    'Rosen, Schnittrosen': 'Roses, cut roses',
    'Tomaten': 'Tomatoes',
    'Kohl-/Steckrüben (Winter)': 'Swedes / Rutabaga (Winter)',
    'Pfingstrosen (auch Strauch)': 'Peonies (incl. tree peonies)',
    'Walnüsse': 'Walnuts',
    'Sudangras, Zuckerhirse': 'Sudan grass, Sweet sorghum',
    'Sommer-Emmer/ -Einkorn': 'Spring emmer / einkorn',
    'Sommerroggen': 'Spring rye',
    'Rhizinus': 'Castor oil plant',
    'Dahlien (Garten-Dahlie)': 'Dahlias',
    'Korbweiden': 'Basket willows (Osier)',
    'Lilien (Türkenbund)': 'Lilies (Martagon lily)',
    'Kleemischung (o.Buchshornklee)': 'Clover mixture (excl. fenugreek)',
    'Färberdisteln': 'Safflower',
    'Sonstige Obstanlagen': 'Other fruit plantations',
    'Mohn (Schlafmohn, Backmohn)': 'Poppy (Opium poppy, Baking poppy)',
    'Kornblumen': 'Cornflowers',
    'Wiesenknopf (Kl. W., Pimpine.)': 'Burnet (Salad burnet)',
    'Malven (Wilde Malve)': 'Mallows (Common mallow)',
    'Koriander': 'Coriander / Cilantro',
    'Salatgurke (auch Einlegegurke)': 'Cucumber (incl. pickling cucumber)',
    'Wicken (Pannoni./Zottel/Saat)': 'Vetches (Hungarian/Hairy/Common)',
    'Winter-Emmer/ -Einkorn': 'Winter emmer / einkorn',
    'Winterrübsen (auch Rübsamen)': 'Winter turnip rape',
    'Esparsette': 'Sainfoin',
    'Beerenobst zur Vermehrung': 'Berries for propagation',
    'Gemüserübsen': 'Vegetable turnip rape (Broccoli raab)',
    'NFF: Dauergrünlandnutzung': 'Non-agricultural area: Permanent grassland use',
    'Veilchen und Stiefmütterchen': 'Violets and Pansies',
    'Aufforstung': 'Afforestation',
    'Paprika, Chilli, Peperoni': 'Bell peppers, Chili, Peperoni',
    'Melone (Citrullus) (Wasserm.)': 'Watermelon',
    'Rohrglanzgras': 'Reed canary grass',
    'Gemüserübe': 'Turnip',
    'Möhren-/Zuckerhirse': 'Sorghum (Broomcorn / Sweet sorghum)',
    'DK aus Erzeugung genommen': 'Permanent crops taken out of production',
    'SchutzstreifenErosion(nur AUM)': 'Erosion protection strip (only AUM)',
    'Quinoa': 'Quinoa',
    'Riesenweizengras/Szarvasi-Gras': 'Tall wheatgrass / Szarvasi grass',
    'Aufforstung Ländl.Raum': 'Afforestation in rural areas',
    'Streuobst (ohne Wiesennutzung)': 'Meadow orchards (without meadow use)',
    'NFF: Ackernutzung': 'Non-agricultural area: Arable use',
    'Leindotter': 'Camelina / False flax',
    'Schwarzkümmel': 'Black cumin (Nigella sativa)',
    'Kerbel (auch Wiesenkerbel)': 'Chervil (incl. Cow parsley)',
    'Rosmarin': 'Rosemary',
    'Artemisia (Wer., Estr., Beif.)': 'Artemisia (Wormwood, Tarragon, Mugwort)',
    'Blühfläche (nur AUM)': 'Flower area (only AUM)',
    'Melissen (Zitronenmelisse)': 'Lemon balm',
    'Ringelblumen (Garten-R.)': 'Marigolds (Calendula)',
    'Salbei (auch Buntschopf)': 'Sage (incl. Painted sage)',
    'Schwarzer Senf': 'Black mustard',
    'Oregano (Majoran, Dost)': 'Oregano (Marjoram)',
    'Begonien': 'Begonias',
    'Knorpelmöhren (Bischofskraut)': "Bishop's weed (Ammi majus)",
    'Bohnenkräuter': 'Savory (Satureja)',
    'Unbefestigte Mieten AL': 'Unpaved clamps/heaps on Arable Land',
    'Löwenzahn': 'Dandelion',
    'Rebland': 'Vineyards',
    'Kümmel (Echter Kümmel)': 'Caraway',
    'Ackerbohnen-/Dicke Bohne': 'Field beans / Broad beans',
    'Silomais': 'Silage maize',
    'Grünland': 'Grassland',
    'Mais (ohne Silomais)': 'Maize (excl. silage maize)',
    'Kond.-Brache (Selbstbegrünung)': 'Conditionality fallow (natural greening)',
    'Streuobst (Grünlandnutzung)': 'Meadow orchards (grassland use)',
    'Futtererbsen': 'Fodder peas',
    'Mehrjährige Buntbrachen (AUM)': 'Perennial colorful fallows (AUM)',
    'Luzerne-Gras': 'Alfalfa-grass',
    'ÖR 1a Freiwillige Stilllegung': 'Eco-scheme 1a Voluntary set-aside',
    'Kond.-Brache (aktive Begrünung': 'Conditionality fallow (active greening)',
    'Petersilie': 'Parsley',
    'Kleemischung': 'Clover mixture',
    'Winterdurum (Hartweizen)': 'Winter durum wheat',
    'beetweiser Anbau von Gemüse': 'Bed cultivation of vegetables',
    'Brache (im Rahmen VNS)': 'Fallow (under contractual nature conservation)',
    'Blühstreifen (AUM-Altmaßnahme)': 'Flower strips (old AUM measure)',
    'Gemenge Getr./Leg.(mehr Getr.)': 'Mixed cereals/legumes (more cereals)',
    '(Heide (DGL etabl. Praktiken)': 'Heathland (Permanent grassland established practices)',
    'Gemenge Leg./ Getr.(mehr Leg.)': 'Mixed legumes/cereals (more legumes)',
    'Garten-Senkfrauke-, Rucola': 'Rocket / Arugula',
    'Brache (einj. Blühmisch.)': 'Fallow (annual flower mixture)',
    'Randstreifen (Acker/DK)': 'Edge strips (Arable/Permanent crops)',
    'Riesenkürbis': 'Giant pumpkin',
    'Steinobst z.B. Kirsche, Pflaum': 'Stone fruit e.g., cherries, plums',
    'Gartenkürbis': 'Pumpkin / Squash',
    'beetweise Anbau Zierpflanzen': 'Bed cultivation of ornamental plants',
    'Erosionsschutzstreifen (AUM)': 'Erosion protection strips (AUM)',
    'Topinambur': 'Jerusalem artichoke',
    'beetweise Anbau Kräuter/Gewürz': 'Bed cultivation of herbs/spices',
    'Basilikum': 'Basil',
    'Wermut-, Estragon-, Beifuß': 'Wormwood, Tarragon, Mugwort',
    'Gras-Leguminosen  (mehr Leg.)': 'Grass-legumes (more legumes)',
    'Naturschutzfläche (2021/2115)': 'Nature conservation area (2021/2115)',
    'ÖR 1d Altgrasstreifen DGL': 'Eco-scheme 1d Old grass strips on permanent grassland',
    'Weißer Senf, Gelber Senf': 'White mustard, Yellow mustard',
    'Wildsamenvermehrung': 'Wild seed multiplication',
    'Uferrandstreifenprogramm (AUM)': 'Riparian buffer strip program',
    'DK aus der Erzeugung genommen': 'Permanent crops taken out of production',
    'Kohlrübe, -/Steckrüben': 'Swedes / Rutabaga',
    'Gurken': 'Cucumbers',
    'Klee': 'Clover',
    'Wicken': 'Vetches',
    'ÖR 1b Blühfläche auf AL': 'Eco-scheme 1b Flower area on arable land',
    'Heidekraut': 'Heather',
    'Wildpflanzenmischung (AUM)': 'Wild plant mixture',
    'Winterrübsen': 'Winter turnip rape',
    'Ringelblumen': 'Marigolds (Calendula)',
    'Lein, Flachs': 'Flax / Linseed',
    'Sommerrübsen': 'Spring turnip rape',
    'Mais-Mischkulturen (ohne Leg.)': 'Maize mixed crops (without legumes)',
    'Rispenhirse': 'Proso millet',
    'Goldrute': 'Goldenrod',
    'Melone': 'Melon',
    'beetweise Kräuter/Gewürz ab 5': 'Bed cultivation of herbs/spices (5 or more species)',
    'beetweiser Anbau Gemüse ab 5 K': 'Bed cultivation of vegetables (5 or more crops)',
    'beetweiser Anbau Gemüse bis 4': 'Bed cultivation of vegetables (up to 4 crops)',
    'Gemenge Getr./Leg.(mehrG./o.M)': 'Mixed cereals/legumes (more cereals/without maize)',
    'Gemenge Leg./Getr.(mehrL./o.M)': 'Mixed legumes/cereals (more legumes/without maize)',
    'Mais-Mischkulturen': 'Maize mixed crops',
    'beetweise Zierpflanzen ab 5 K.': 'Bed cultivation of ornamental plants (5 or more crops)',
    'Versuchsflächen beihilfef. Kul': 'Eligible trial plots crops',
    'beetweise Zierpflanzen bis 4 K': 'Bed cultivation of ornamental plants (up to 4 crops)',
    'beetweise Küchenkräuter bis 4': 'Bed cultivation of culinary herbs (up to 4 species)',
    'Brauner Senf': 'Brown mustard',
    'Trüffel': 'Truffles',
    'Gladiolen (Gartengladiole)': 'Gladiolus'
}
mapping_df = pd.DataFrame(list(crop_map_de_en.items()), columns=['Original_Name', 'English_Name'])
mapping_dict = dict(zip(mapping_df['Original_Name'], mapping_df['English_Name']))

############################################
# ----------------- INPUTS -----------------
############################################




# raster di riferimento
with rasterio.open('/ocean/work/data_SR/Cologne/S1_clipped_D37/clipped_S1A_IW_GRDH_1SDV_20190103T055010_MN02_RL5110.vv.GTC') as src:
    meta = src.meta.copy()
    transform = src.transform
    out_shape = (src.height, src.width)
    raster_crs = src.crs

# Shapefile di input
orig_shp = gpd.read_file('/ocean/work/data_SR/Cologne/shapefiles/shapefile_Ruhr_nord.shp')


############################################
# ----------------- OUTPUTS -----------------
############################################
year = 2021
dir_out_shp = '/ocean/work/data_SR/Cologne/shapefiles/'
os.makedirs(dir_out_shp, exist_ok = True)
dir_out_rast = '/ocean/work/data_SR/Cologne/rasters'
os.makedirs(dir_out_rast, exist_ok = True)


############################################
# -------------- PROCESSING ----------------
############################################

# Riproietto
orig_shp = orig_shp.to_crs(raster_crs)
#orig_shp = orig_shp[orig_shp['AREA_HA']>1].copy()
print(orig_shp.shape[0])

# Aggiungo le colonne con la data di trapianto
years = orig_shp['VALIDFROM'].unique()
for year in years:
    filename_shp = f'landuse_upd_{year}.shp'
    filename_rast = f'landuse_upd_{year}.tif'
    shape_year = orig_shp[orig_shp['VALIDFROM']==year].copy()
    print(shape_year.shape[0])
    shape_year['BEGINLIFES'] = pd.to_datetime(shape_year['BEGINLIFES'], format='%d/%m/%y')

    # 2. Estrarre giorno e mese come numeri interi
    shape_year['DAY'] = shape_year['BEGINLIFES'].dt.day
    shape_year['MONTH'] = shape_year['BEGINLIFES'].dt.month
    shape_year['RASTER_ID'] = shape_year.index+1
    shape_year['BEGINLIFES'] = shape_year['BEGINLIFES'].astype(str)

    shape_year['CROP'] = shape_year['CODE_TXT'].astype(str).str.strip().replace(mapping_dict)
    shape_year.to_file(os.path.join(dir_out_shp,filename_shp))

    rasterize_func(shape_year,os.path.join(dir_out_rast,filename_rast),'RASTER_ID',transform,raster_crs,out_shape)







