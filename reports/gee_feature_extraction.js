// =========================================================================
// 1. تحميل نقاط البيانات وتحديد إعدادات النطاق المكاني والزمني
// =========================================================================
var points = ee.FeatureCollection('projects/new01-516915/assets/value_points');

var bufferRadiusMeters = 250;
var startDate = '2025-01-01';
var endDate   = '2026-12-01';

// حفظ الإحداثيات الأصلية كخصائص صريحة قبل عمل Buffer
var pointsWithCoords = points.map(function(f) {
  var coords = f.geometry().coordinates();
  return f.set({
    'lon_orig': coords.get(0),
    'lat_orig': coords.get(1)
  });
});

var bufferedPoints = pointsWithCoords.map(function(f) {
  return f.buffer(bufferRadiusMeters);
});

// =========================================================================
// 2. Sentinel-2 SR: حساب NDVI و NDBI و MNDWI
// =========================================================================
function maskS2clouds(image) {
  var scl = image.select('SCL');
  var mask = scl.neq(3)
    .and(scl.neq(8))
    .and(scl.neq(9))
    .and(scl.neq(10))
    .and(scl.neq(11));
  return image.updateMask(mask).divide(10000);
}

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(bufferedPoints.geometry().bounds())
  .filterDate(startDate, endDate)
  .map(maskS2clouds)
  .map(function(img) {
    var ndvi  = img.normalizedDifference(['B8', 'B4']).rename('NDVI');
    var ndbi  = img.normalizedDifference(['B11', 'B8']).rename('NDBI');
    var mndwi = img.normalizedDifference(['B3', 'B11']).rename('MNDWI');
    return img.addBands([ndvi, ndbi, mndwi]);
  });

var s2Median = s2.select(['NDVI', 'NDBI', 'MNDWI']).median();

// =========================================================================
// 3. Elevation و Slope (من SRTM 30m)
// =========================================================================
var dem = ee.Image('USGS/SRTMGL1_003').select('elevation').rename('elevation');
var slope = ee.Terrain.slope(dem).rename('slope_deg');

// =========================================================================
// 4. VIIRS Night Lights
// =========================================================================
var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterBounds(bufferedPoints.geometry().bounds())
  .filterDate(startDate, endDate)
  .select('avg_rad')
  .mean()
  .rename('viirs_nightlights');

// =========================================================================
// 5. Built-up Share و Built-up Change و Land Cover Mode (Dynamic World)
// =========================================================================
var dwCurrent = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterBounds(bufferedPoints.geometry().bounds())
  .filterDate('2025-01-01', '2026-12-01');

var builtCurrent = dwCurrent.select('built').mean().rename('built_up_share');
var landCoverMode = dwCurrent.select('label').mode().rename('land_cover_mode');

var dwBaseline = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterBounds(bufferedPoints.geometry().bounds())
  .filterDate('2020-01-01', '2021-12-31');

var builtBaseline = dwBaseline.select('built').mean();
var builtUpChange = builtCurrent.subtract(builtBaseline).rename('built_up_change');

// =========================================================================
// 6. حساب المتوسط للفيتشرات المستمرة + الفئة السائدة للغطاء الأرضي
// =========================================================================
var meanStack = ee.Image.cat([
  s2Median,
  viirs,
  dem,
  slope,
  builtCurrent,
  builtUpChange
]);

var withMeans = meanStack.reduceRegions({
  collection: bufferedPoints,
  reducer: ee.Reducer.mean(),
  scale: 10,
  tileScale: 4
});

// استخراج الفئة السائدة للغطاء الأرضي مع الحفاظ على اسم العمود land_cover_mode
var pointsWithFeatures = landCoverMode.reduceRegions({
  collection: withMeans,
  reducer: ee.Reducer.mode().setOutputs(['land_cover_mode']),
  scale: 10,
  tileScale: 4
}).map(function(f) {
  var origPoint = ee.Geometry.Point([f.get('lon_orig'), f.get('lat_orig')]);
  return f.setGeometry(origPoint);
});

print('First feature check:', pointsWithFeatures.first());

// =========================================================================
// 7. تصدير النتائج إلى Google Drive بصيغة CSV
// =========================================================================
Export.table.toDrive({
  collection: pointsWithFeatures,
  description: 'value_points_remote_sensing_fixed',
  fileFormat: 'CSV',
  selectors: [
    'Ilan_No', 'Ilan_Tarihi', 'lat_orig', 'lon_orig', 'unit_tl_m2',
    'NDVI', 'NDBI', 'MNDWI',
    'viirs_nightlights',
    'elevation', 'slope_deg',
    'built_up_share', 'built_up_change',
    'land_cover_mode'
  ]
});