"""Install the HECRL environments and the DDLP world model."""

import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent


def install(name, revision, files, patch, digest):
    dest = ROOT / ".deps" / name

    def verify(directory):
        checksum = hashlib.sha256()
        for filename in files:
            checksum.update((directory / filename).read_bytes())
        if checksum.hexdigest() != digest:
            raise ValueError(f"Source checksum mismatch in {directory}")

    if dest.exists():
        verify(dest)
        return
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        source = Path(tmp) / "source"
        for filename in files:
            path = source / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/{revision}/{filename}"
            with urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        subprocess.run(
            ["git", "apply", "--no-index", "--unidiff-zero", "--whitespace=error-all", str(ROOT / patch)],
            cwd=source, env=dict(os.environ, GIT_CEILING_DIRECTORIES=tmp), check=True,
        )
        verify(source)
        try:
            source.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            verify(dest)


if __name__ == "__main__":
    install(
        "hecrl", "DanHrmti/HECRL/4ea7ce5abbd3fa2273481c95e73c08f38d75260c",
        ["LICENSE", "envs/scene/scene_env.py", "envs/manip_obj/manip_obj_env.py"],
        "hecrl/tasks.patch", "3df8dc6cfb27ad09d9d9c4117ba079651bf69b76ebe9d353d1402848df2ffba6",
    )
    install(
        "lpwm-dev", "taldatech/lpwm/4cf53c403433e64c01652ac2adbec66231a46dea",
        ["LICENSE", "models.py", "modules/modules.py", "modules/vision_modules.py",
         "utils/loss_functions.py", "utils/util_func.py"],
        "ddlp/eclair.patch", "746d2d159f62bb126f1af3a252ac2a2bcf859bd7f1105597ae4d7ba1864db292",
    )
