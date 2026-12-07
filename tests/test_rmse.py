import math
import os
import sys

import geopandas as gpd
import pytest
from shapely.geometry import LineString, MultiPoint, Point

repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, repo_root)

import rmse


def test_calc_rmse_valid_values():
    result = rmse.calc_rmse([3.0, 4.0])
    assert math.isclose(result, math.sqrt(12.5), rel_tol=1e-9)


def test_calc_rmse_empty_raises_value_error():
    with pytest.raises(ValueError, match="no valid transect intersection"):
        rmse.calc_rmse([])


def test_find_distances_with_synthetic_shapely_geometries():
    transects = gpd.GeoDataFrame(
        {"TransOrder": [1, 2, 3]},
        geometry=[
            LineString([(0, 0), (10, 0)]),
            LineString([(0, 5), (10, 5)]),
            LineString([(0, 10), (10, 10)]),
        ],
    )
    # Transect 1: 1 point each, distance = 2.5
    # Transect 2: 2 points in fst (ambiguous, should be skipped)
    # Transect 3: 0 points in snd (should be skipped)
    fst = MultiPoint([Point(2.0, 0.0), Point(1.0, 5.0), Point(4.0, 5.0), Point(3.0, 10.0)])
    snd = MultiPoint([Point(4.5, 0.0), Point(6.0, 5.0)])

    distances = rmse.find_distances(transects, fst, snd)

    assert len(distances) == 1
    assert math.isclose(distances[0], 2.5, rel_tol=1e-9)


def test_find_distances_handles_single_point_and_empty_geometry():
    transects = gpd.GeoDataFrame(
        {"TransOrder": [1]},
        geometry=[LineString([(0, 0), (10, 0)])],
    )
    assert rmse.find_distances(transects, Point(1.0, 0.0), Point(4.0, 0.0)) == [3.0]
    assert rmse.find_distances(transects, MultiPoint(), Point(4.0, 0.0)) == []


def test_cli_parser_flags():
    args = rmse.build_parser().parse_args(
        [
            "--transects",
            "t.shp",
            "--predicted",
            "p.shp",
            "--truth",
            "g.shp",
            "--utm-crs",
            "EPSG:32604",
            "--no-river-removal",
        ]
    )
    assert args.transects == "t.shp"
    assert args.predicted == "p.shp"
    assert args.truth == "g.shp"
    assert args.utm_crs == "EPSG:32604"
    assert args.no_river_removal is True
