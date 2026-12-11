import numpy as np
import pytest

from mouse_seizure.io import parse_name, read_mat


def test_parse_train_and_test_names() -> None:
    assert parse_name("Day3_M5") == ("train", "train_M5")
    assert parse_name("20240209_M3_MAT") == ("test", "test_M3")


def test_split_prefix_separates_animals() -> None:
    assert parse_name("Day1_M3")[1] != parse_name("20240209_M3_MAT")[1]


@pytest.mark.parametrize("stem", ["foo", "Day1_M", "20240209_M3", "day1_m3"])
def test_unrecognised_name_raises(stem: str) -> None:
    with pytest.raises(ValueError, match=stem):
        parse_name(stem)


@pytest.mark.parametrize("column", [False, True])
def test_read_mat_ravels_either_orientation(tmp_path, write_mat, column: bool) -> None:
    ecog = np.arange(10.0)
    labels = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 0])
    path = write_mat(
        tmp_path / "Day1_M1.mat", ecog, labels, 1000.0, column=column, mid=7
    )
    raw = read_mat(path)
    assert raw.ecog.ndim == raw.labels.ndim == 1
    np.testing.assert_array_equal(raw.ecog, ecog)
    np.testing.assert_array_equal(raw.labels, labels)
    assert raw.fs == 1000.0
    assert raw.mid_field == 7.0


def test_length_mismatch_names_file(tmp_path) -> None:
    import h5py

    path = tmp_path / "Day2_M4.mat"
    with h5py.File(path, "w") as f:
        rec = f.create_group("rec")
        rec["ecog"] = np.zeros((1, 10))
        rec["SWDlabel"] = np.zeros((1, 9), dtype=np.uint8)
        rec["fs"] = np.array([[1000.0]])
        rec["mID"] = np.array([[1.0]])
    with pytest.raises(ValueError, match="Day2_M4.mat"):
        read_mat(path)


def test_unreadable_file_names_file(tmp_path) -> None:
    path = tmp_path / "Day2_M5.mat"
    path.write_bytes(b"not hdf5")
    with pytest.raises(OSError, match="Day2_M5.mat"):
        read_mat(path)
