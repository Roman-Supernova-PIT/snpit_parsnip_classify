import importlib.metadata

import snpit_parsnip


def test_version_matches_the_distribution_metadata():
    assert snpit_parsnip.__version__ == importlib.metadata.version("roman_snpit_parsnip")


def test_the_distribution_installs_only_the_snpit_parsnip_package():
    top_level = set()
    for file in importlib.metadata.files("roman_snpit_parsnip") or []:
        first = file.parts[0]
        is_metadata = first.endswith((".dist-info", ".egg-info", ".pth")) or first.startswith("__")
        # The console script is installed outside site-packages ("../../../bin/...").
        is_script = first == ".."
        if not is_metadata and not is_script:
            top_level.add(first)
    # An editable install lists no package files, only its metadata and a path hook.
    assert top_level <= {"snpit_parsnip"}
