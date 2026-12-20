# Data Dictionary — Istanbul Land Valuation Dataset (Public Anonymized)

> **Privacy Notice:** In compliance with course guidelines, raw listing URLs and `Ilan_No` identifiers are excluded from this public dataset and retained only in the private project appendix.

| Column | Type | Unit / Values | Source | Description |
| :--- | :--- | :--- | :--- | :--- |
| `parcel_id` | string | ID (`IST-001`..`IST-300`) | Anonymized | Anonymous parcel identifier |
| `listing_date` | string | DD/MM/YYYY | Listing Metadata | Date the land listing was recorded (Nov–Dec 2026) |
| `district` | string | Name (39 İlçeler) | OpenStreetMap / Spatial Join | Istanbul district (İlçe) name |
| `latitude` | float | degrees (WGS84) | Parcel Coordinate | WGS84 latitude |
| `longitude` | float | degrees (WGS84) | Parcel Coordinate | WGS84 longitude |
| `x` | float | meters (EPSG:32635) | Projected CRS (UTM Zone 35N) | Projected Easting coordinate |
| `y` | float | meters (EPSG:32635) | Projected CRS (UTM Zone 35N) | Projected Northing coordinate |
| `unit_tl_m2` | float | TRY / m² | Computed (`Fiyat_TL / m2`) | Target label: unit land price per square meter |
| `Fiyat_TL` | float | TRY | Listing Metadata | Asking total price in Turkish Lira |
| `m2` | float | m² | Listing Metadata | Parcel area in square meters |
| `land_category` | string | category | Listing Metadata | Normalized land category slug |
| `Imar_Durumu` | string | category | Listing Metadata | Zoning / development status |
| `Tapu_Durumu` | string | category | Listing Metadata | Title deed status |
| `Kimden` | string | category | Listing Metadata | Seller type |
| `Kaks_Emsal` | string | ratio / text | Listing Metadata | Floor area ratio (Emsal / KAKS) |
| `Gabari` | string | meters / text | Listing Metadata | Maximum permitted building height |
| `has_exact_coords` | bool | boolean | Listing Metadata | Whether exact map coordinate was available |
| `dist_main_road_m` | float | meters | OpenStreetMap (local GPKG) | Nearest main road distance (EPSG:32635) |
| `dist_supermarket_m` | float | meters | OpenStreetMap (local GPKG) | Nearest supermarket distance |
| `n_supermarket_1000m` | int | count | OpenStreetMap (local GPKG) | Supermarkets within 1000 m |
| `n_supermarket_3000m` | int | count | OpenStreetMap (local GPKG) | Supermarkets within 3000 m |
| `dist_school_m` | float | meters | OpenStreetMap (local GPKG) | Nearest school distance |
| `n_school_1000m` | int | count | OpenStreetMap (local GPKG) | Schools within 1000 m |
| `n_school_3000m` | int | count | OpenStreetMap (local GPKG) | Schools within 3000 m |
| `dist_hospital_m` | float | meters | OpenStreetMap (local GPKG) | Nearest hospital distance |
| `dist_park_m` | float | meters | OpenStreetMap (local GPKG) | Nearest park distance |
| `dist_public_transport_m` | float | meters | OpenStreetMap (local GPKG) | Nearest rail/metro/tram/ferry station distance |
| `dist_coastline_m` | float | meters | OpenStreetMap (local GPKG) | Nearest coastline distance |
| `dist_waterway_m` | float | meters | OpenStreetMap (local GPKG) | Nearest river/stream/canal distance |
| `NDVI` | float | index [-1, 1] | GEE Sentinel-2 SR (2025–2026) | Mean vegetation index in 250 m buffer (10 m) |
| `NDBI` | float | index [-1, 1] | GEE Sentinel-2 SR (2025–2026) | Mean built-up index in 250 m buffer (10 m) |
| `MNDWI` | float | index [-1, 1] | GEE Sentinel-2 SR (2025–2026) | Mean water index in 250 m buffer (10 m) |
| `viirs_nightlights` | float | nW·cm⁻²·sr⁻¹ | GEE NOAA VIIRS (2025–2026) | Mean nighttime light radiance in 250 m buffer |
| `elevation` | float | meters | GEE SRTM 30 m | Mean terrain elevation in 250 m buffer |
| `slope_deg` | float | degrees | GEE SRTM 30 m | Mean terrain slope in 250 m buffer |
| `built_up_share` | float | proportion [0, 1] | GEE Dynamic World (2025–2026) | Mean built-up probability in 250 m buffer |
| `built_up_change` | float | delta proportion | GEE Dynamic World (2025–26 vs 2020–21) | Built-up share change over 5 years |
| `land_cover_mode` | int | class 0–8 | GEE Dynamic World (2025–2026) | Dominant land cover class in 250 m buffer |
