import importlib
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / 'tools'
CREATE_DATA_PATH = TOOLS_DIR / 'create_data.py'


def _install_nuscenes_stubs(monkeypatch):
    """Put tools/ on sys.path and stub existing heavy-dependency submodules."""
    monkeypatch.syspath_prepend(str(TOOLS_DIR))
    for name in list(sys.modules):
        if name == 'data_converter' or name.startswith('data_converter.'):
            monkeypatch.delitem(sys.modules, name, raising=False)

    data_converter_pkg = importlib.import_module('data_converter')

    create_gt_mod = types.ModuleType('data_converter.create_gt_database')
    create_gt_mod.create_groundtruth_database = MagicMock()
    monkeypatch.setitem(sys.modules, 'data_converter.create_gt_database', create_gt_mod)
    monkeypatch.setattr(
        data_converter_pkg, 'create_gt_database', create_gt_mod, raising=False
    )

    nusc_mod = types.ModuleType('data_converter.nuscenes_converter')
    nusc_mod.create_nuscenes_infos = MagicMock()
    nusc_mod.export_2d_annotation = MagicMock()
    monkeypatch.setitem(sys.modules, 'data_converter.nuscenes_converter', nusc_mod)
    monkeypatch.setattr(
        data_converter_pkg, 'nuscenes_converter', nusc_mod, raising=False
    )

    return nusc_mod


def test_create_data_nuscenes_mini_without_optional_converters(monkeypatch):
    """Running create_data for nuscenes must not fail on missing optional converters."""
    nusc_mod = _install_nuscenes_stubs(monkeypatch)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            str(CREATE_DATA_PATH),
            'nuscenes',
            '--root-path',
            './data/nuscenes',
            '--out-dir',
            './data/nuscenes',
            '--extra-tag',
            'nuscenes',
            '--version',
            'v1.0-mini',
            '--canbus',
            './data',
        ],
    )

    runpy.run_path(str(CREATE_DATA_PATH), run_name='__main__')

    nusc_mod.create_nuscenes_infos.assert_called_once_with(
        './data/nuscenes',
        './data/nuscenes',
        './data',
        'nuscenes',
        version='v1.0-mini',
        max_sweeps=10,
    )
    assert nusc_mod.export_2d_annotation.call_count == 2


def test_create_data_nuscenes_full_without_optional_converters(monkeypatch):
    """Running create_data for full nuscenes invokes trainval and test prep."""
    nusc_mod = _install_nuscenes_stubs(monkeypatch)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            str(CREATE_DATA_PATH),
            'nuscenes',
            '--root-path',
            './data/nuscenes',
            '--out-dir',
            './data/nuscenes',
            '--extra-tag',
            'nuscenes',
            '--version',
            'v1.0',
            '--canbus',
            './data',
        ],
    )

    runpy.run_path(str(CREATE_DATA_PATH), run_name='__main__')

    assert nusc_mod.create_nuscenes_infos.call_count == 2
    assert nusc_mod.export_2d_annotation.call_count == 3


@pytest.mark.parametrize(
    ('dataset_args', 'expected_module'),
    [
        (['lyft', '--version', 'v1.01', '--out-dir', './data'], 'lyft_converter'),
        (['kitti', '--out-dir', './data'], 'kitti_converter'),
        (['scannet', '--out-dir', './data'], 'indoor_converter'),
        (['s3dis', '--out-dir', './data'], 'indoor_converter'),
        (['sunrgbd', '--out-dir', './data'], 'indoor_converter'),
    ],
)
def test_create_data_missing_converter_raises_on_use(
    monkeypatch, dataset_args, expected_module
):
    """Selecting an unavailable dataset still raises ImportError when invoked."""
    _install_nuscenes_stubs(monkeypatch)
    monkeypatch.setattr(sys, 'argv', [str(CREATE_DATA_PATH), *dataset_args])

    with pytest.raises(ImportError, match=expected_module):
        runpy.run_path(str(CREATE_DATA_PATH), run_name='__main__')


def test_create_data_help_succeeds_without_optional_converters(monkeypatch):
    """Running create_data.py --help exits cleanly without optional converters."""
    _install_nuscenes_stubs(monkeypatch)
    monkeypatch.setattr(sys, 'argv', [str(CREATE_DATA_PATH), '--help'])

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(CREATE_DATA_PATH), run_name='__main__')

    assert exc_info.value.code == 0
