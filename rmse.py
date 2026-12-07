import argparse
import numpy as np
import geopandas as gpd


EPSILON = 2 ** -16  # Small epsilon value to find points very close to the transect
UTM_ZONE_3N = "EPSG:32603"  # EPSG code for UTM zone 3N projection
RIVER_REMOVAL = True
RIVER_REMOVAL_IDS = [17336, 17335, 17334, 17333, 17332]


def _iter_geoms(geom):
    """Return a flat list of constituent geometries for single or multi-part shapely objects."""
    if geom is None or geom.is_empty:
        return []
    if hasattr(geom, "geoms"):
        return list(geom.geoms)
    return [geom]


def calc_rmse(errs):
    """Calculate Root Mean Square Error (RMSE) for a non-empty sequence of distance errors."""
    errs = np.asarray(errs, dtype=float)
    if errs.size == 0:
        raise ValueError("Cannot calculate RMSE: no valid transect intersection distances found.")
    return float(np.sqrt(np.square(errs).mean()))


def find_distances(transects, fst, snd):
    """Compute pairwise distances between single intersection points along each transect."""
    distances = []
    fst_geoms = _iter_geoms(fst)
    snd_geoms = _iter_geoms(snd)

    for transect in transects.itertuples():
        transect_geom = transect.geometry
        fst_points = [point for point in fst_geoms if point.distance(transect_geom) < EPSILON]
        snd_points = [point for point in snd_geoms if point.distance(transect_geom) < EPSILON]

        # Ensure there's exactly one intersecting point in each list
        if len(fst_points) == len(snd_points) == 1:
            dist = fst_points[0].distance(snd_points[0])
            distances.append(dist)
    return distances


def calc_transects_rmse(
    transects,
    true_shp_path,
    predicted_shp_path,
    utm_crs=UTM_ZONE_3N,
    river_removal=RIVER_REMOVAL,
):
    """Calculate transect distances and RMSE between ground-truth and predicted coastline shapefiles."""
    gdf1 = gpd.read_file(true_shp_path)
    gdf2 = gpd.read_file(predicted_shp_path)

    if river_removal:
        transects = transects[~(transects["TransOrder"].isin(RIVER_REMOVAL_IDS))]

    transects = transects.to_crs(utm_crs)
    gdf1 = gdf1.to_crs(utm_crs)
    gdf2 = gdf2.to_crs(utm_crs)

    gdf1_union = gdf1.unary_union.intersection(transects.unary_union)
    gdf2_union = gdf2.unary_union.intersection(transects.unary_union)

    distances = find_distances(transects, gdf1_union, gdf2_union)
    rmse = calc_rmse(distances)
    return distances, rmse


def build_parser():
    """Build the CLI argument parser for coastline RMSE evaluation."""
    parser = argparse.ArgumentParser(
        description="Compute transect-based coastline RMSE between predicted and ground-truth shapefiles."
    )
    parser.add_argument("--transects", required=True, help="Path to transects shapefile (.shp)")
    parser.add_argument("--predicted", required=True, help="Path to predicted coastline shapefile (.shp)")
    parser.add_argument("--truth", required=True, help="Path to ground-truth coastline shapefile (.shp)")
    parser.add_argument(
        "--utm-crs",
        default=UTM_ZONE_3N,
        help=f"Target projected CRS for distance calculation (default: {UTM_ZONE_3N})",
    )
    parser.add_argument(
        "--no-river-removal",
        action="store_true",
        help="Disable removal of river-mouth transect IDs",
    )
    parser.add_argument(
        "--baseline-id",
        type=int,
        default=117,
        help="BaselineID to filter transects (default: 117)",
    )
    return parser


def main(argv=None):
    """CLI entry point for computing overall and regional coastline RMSE."""
    args = build_parser().parse_args(argv)
    river_removal = not args.no_river_removal

    transects = gpd.read_file(args.transects)
    if args.baseline_id is not None and "BaselineID" in transects.columns:
        transects = transects[transects["BaselineID"] == args.baseline_id]

    regions = [
        ("Overall", transects),
        ("Region 1 (Western Coastline)", transects[transects["TransOrder"] >= 17443]),
        ("Region 2 (Northern Cliff)", transects[(transects["TransOrder"] < 17443) & (transects["TransOrder"] >= 17394)]),
        ("Region 3 (Central Shoreline)", transects[(transects["TransOrder"] < 17394) & (transects["TransOrder"] >= 17370)]),
        ("Region 4 (Town Shoreline)", transects[(transects["TransOrder"] < 17370) & (transects["TransOrder"] >= 17337)]),
        ("Region 5 (East Shoreline and Cliff)", transects[transects["TransOrder"] < 17337]),
    ]

    for label, region_gdf in regions:
        if region_gdf.empty:
            print(f"{label}: skipped (0 transects)")
            continue
        try:
            distances, rmse_val = calc_transects_rmse(
                region_gdf,
                args.truth,
                args.predicted,
                utm_crs=args.utm_crs,
                river_removal=river_removal,
            )
            print(f"{label}: RMSE={rmse_val:.4f} m (n={len(distances)})")
        except ValueError as exc:
            print(f"{label}: warning - {exc}")


if __name__ == "__main__":
    main()
