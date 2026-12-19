from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
UI_DIR = ROOT / "ui"
DESKTOP_DIR = UI_DIR / "desktop"
DIST_DIR = ROOT / "dist"
RELEASE_DIR = ROOT / "release"
REQUIREMENTS_DIR = ROOT / "requirements"

BACKEND_DIST_DIR = DIST_DIR / "backend"
DESKTOP_DIST_DIR = DIST_DIR / "desktop"
DESKTOP_UNPACKED_DIR = DESKTOP_DIST_DIR / "win-unpacked"
DRIVER_DIST_DIR = DIST_DIR / "driver"
PYINSTALLER_BUILD_DIR = ROOT / "build" / "pyinstaller"
DESKTOP_BACKEND_STAGING_DIR = DESKTOP_DIR / "backend"

UI_PACKAGE_JSON = UI_DIR / "package.json"
UI_PACKAGE_LOCK = UI_DIR / "package-lock.json"
DESKTOP_PACKAGE_JSON = DESKTOP_DIR / "package.json"
DESKTOP_PACKAGE_LOCK = DESKTOP_DIR / "package-lock.json"
ENGINE_INIT = ROOT / "src" / "earloop" / "__init__.py"


def read_json_version(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    version = payload.get("version")
    if not isinstance(version, str) or not version.strip():
        raise RuntimeError(f"Не удалось прочитать версию из {path}")
    return version.strip()


def read_project_version() -> str:
    engine_source = ENGINE_INIT.read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', engine_source)
    if not match or not match.group(1).strip():
        raise RuntimeError(f"Не удалось прочитать __version__ из {ENGINE_INIT}")
    return match.group(1).strip()


def to_npm_semver(version: str) -> str:
    """Convert EarLoop's display version to the SemVer required by npm/Electron."""
    normalized = version.strip()
    semver_pattern = re.compile(
        r"^\d+\.\d+\.\d+"
        r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
        r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
    )
    if semver_pattern.fullmatch(normalized):
        return normalized

    dotted_prerelease = re.fullmatch(
        r"(\d+\.\d+\.\d+)\.(alpha|beta|rc)\.(\d+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if dotted_prerelease:
        base, label, number = dotted_prerelease.groups()
        return f"{base}-{label.lower()}.{number}"

    pep440_prerelease = re.fullmatch(
        r"(\d+\.\d+\.\d+)(a|b|rc)(\d+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if pep440_prerelease:
        base, label, number = pep440_prerelease.groups()
        npm_label = {"a": "alpha", "b": "beta", "rc": "rc"}[label.lower()]
        return f"{base}-{npm_label}.{number}"

    raise RuntimeError(
        f"Версия {version!r} не преобразуется в npm SemVer. "
        "Используйте X.Y.Z, X.Y.Z.beta.N или X.Y.Z-beta.N."
    )


def sync_json_version(
    path: Path,
    version: str,
    *,
    lockfile: bool = False,
    display_version: str | None = None,
) -> bool:
    payload = json.loads(path.read_text(encoding="utf-8"))
    changed = payload.get("version") != version
    payload["version"] = version
    if display_version is not None:
        changed = changed or payload.get("earloopDisplayVersion") != display_version
        payload["earloopDisplayVersion"] = display_version
    if lockfile:
        root_package = payload.get("packages", {}).get("")
        if not isinstance(root_package, dict):
            raise RuntimeError(f"В {path} отсутствует корневая запись packages['']")
        changed = changed or root_package.get("version") != version
        root_package["version"] = version
    if changed:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return changed


def sync_project_versions() -> None:
    changed_paths = [
        path
        for path, lockfile, include_display_version in (
            (UI_PACKAGE_JSON, False, True),
            (UI_PACKAGE_LOCK, True, False),
            (DESKTOP_PACKAGE_JSON, False, True),
            (DESKTOP_PACKAGE_LOCK, True, False),
        )
        if sync_json_version(
            path,
            NPM_PROJECT_VERSION,
            lockfile=lockfile,
            display_version=PROJECT_VERSION if include_display_version else None,
        )
    ]
    if changed_paths:
        formatted_paths = ", ".join(str(path.relative_to(ROOT)) for path in changed_paths)
        print(f"== synced npm version {NPM_PROJECT_VERSION} from {ENGINE_INIT.relative_to(ROOT)}: {formatted_paths} ==")
    else:
        print(f"== npm version already synced: {NPM_PROJECT_VERSION} ==")


PROJECT_VERSION = read_project_version()
NPM_PROJECT_VERSION = to_npm_semver(PROJECT_VERSION)
RELEASE_BASENAME = f"EarLoop-{PROJECT_VERSION}-win-x64"
FINAL_DIR = RELEASE_DIR / RELEASE_BASENAME
FINAL_APP_DIR = FINAL_DIR / "EarLoop"
FINAL_ZIP_BASE = RELEASE_DIR / RELEASE_BASENAME
FINAL_ZIP_PATH = RELEASE_DIR / f"{RELEASE_BASENAME}.zip"
LEGACY_FINAL_DIR = RELEASE_DIR / "EarLoop-TestBuild"
LEGACY_FINAL_ZIP = RELEASE_DIR / "EarLoop-TestBuild.zip"
PACKAGED_MAPPER_MODEL = Path(
    "resources/backend/ml_domain_worker/_internal/earloop/resources/models/"
    "model_b_contract_controllable_mlp.npz"
)

LEGACY_BUILD_VENV_DIR = ROOT / ".venv-build"


def isolated_subprocess_env() -> dict[str, str]:
    """Keep IDE/source-root paths from leaking packages across build venvs."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


@dataclass(frozen=True, slots=True)
class BuildTarget:
    key: str
    label: str
    dist_name: str
    file_description: str
    entrypoint: Path
    runtime_requirements: Path
    build_requirements: Path
    build_venv_dir: Path
    preferred_python_version: str
    build_python_env_var: str
    sanity_modules: tuple[str, ...]

    @property
    def bundle_dir(self) -> Path:
        return BACKEND_DIST_DIR / self.dist_name

    @property
    def exe_path(self) -> Path:
        return self.bundle_dir / f"{self.dist_name}.exe"

    @property
    def desktop_stage_dir(self) -> Path:
        return DESKTOP_BACKEND_STAGING_DIR / self.dist_name

    @property
    def desktop_stage_exe(self) -> Path:
        return self.desktop_stage_dir / f"{self.dist_name}.exe"

    @property
    def pyinstaller_work_dir(self) -> Path:
        return PYINSTALLER_BUILD_DIR / self.dist_name


ML_TARGET = BuildTarget(
    key="ml_domain_worker",
    label="ML/Domain Worker",
    dist_name="ml_domain_worker",
    file_description="EarLoop ML Worker",
    entrypoint=ROOT / "run_ml_domain_worker.py",
    runtime_requirements=REQUIREMENTS_DIR / "ml-runtime.txt",
    build_requirements=REQUIREMENTS_DIR / "ml-build.txt",
    build_venv_dir=ROOT / ".venv-build-ml311",
    preferred_python_version="3.11",
    build_python_env_var="EARLOOP_ML_BUILD_PYTHON",
    sanity_modules=("numpy", "colorama", "PyInstaller"),
)

AUDIO_TARGET = BuildTarget(
    key="audio_bridge_worker",
    label="Audio Bridge Worker",
    dist_name="audio_bridge_worker",
    file_description="EarLoop Audio Worker",
    entrypoint=ROOT / "run_audio_bridge_worker.py",
    runtime_requirements=REQUIREMENTS_DIR / "audio-runtime.txt",
    build_requirements=REQUIREMENTS_DIR / "audio-build.txt",
    build_venv_dir=ROOT / ".venv-build-audio314",
    preferred_python_version="3.14",
    build_python_env_var="EARLOOP_AUDIO_BUILD_PYTHON",
    sanity_modules=("numpy", "scipy", "sounddevice", "soundfile", "soundcard", "colorama", "PyInstaller"),
)

BUILD_TARGETS = (ML_TARGET, AUDIO_TARGET)

def resolve_earloop_icon() -> Path:
    package = json.loads(DESKTOP_PACKAGE_JSON.read_text(encoding="utf-8"))
    build_config = package.get("build", {})

    candidates: list[Path] = []

    if isinstance(build_config, dict):
        win_config = build_config.get("win", {})

        if isinstance(win_config, dict):
            win_icon = win_config.get("icon")
            if isinstance(win_icon, str) and win_icon.strip():
                candidates.append(DESKTOP_DIR / win_icon)

        build_icon = build_config.get("icon")
        if isinstance(build_icon, str) and build_icon.strip():
            candidates.append(DESKTOP_DIR / build_icon)

    candidates.extend([
        DESKTOP_DIR / "build" / "icon.ico",
        DESKTOP_DIR / "assets" / "icon.ico",
        UI_DIR / "public" / "icon.ico",
    ])

    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_file() and candidate.suffix.lower() == ".ico":
            return candidate

    raise FileNotFoundError(
        "Не удалось найти EarLoop .ico для worker executables."
    )

def windows_version_tuple(version: str) -> tuple[int, int, int, int]:
    numbers = [int(value) for value in re.findall(r"\d+", version)]
    numbers = (numbers + [0, 0, 0, 0])[:4]
    return tuple(numbers)


def create_worker_version_file(target: BuildTarget) -> Path:
    version_tuple = windows_version_tuple(PROJECT_VERSION)
    version_file = target.pyinstaller_work_dir / "version-info.txt"

    content = f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={version_tuple},
    prodvers={version_tuple},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable(
        '040904B0',
        [
          StringStruct('FileDescription', '{target.file_description}'),
          StringStruct('FileVersion', '{PROJECT_VERSION}'),
          StringStruct('InternalName', '{target.dist_name}'),
          StringStruct('OriginalFilename', '{target.dist_name}.exe'),
          StringStruct('ProductName', 'EarLoop'),
          StringStruct('ProductVersion', '{PROJECT_VERSION}')
        ]
      )
    ]),
    VarFileInfo([
      VarStruct('Translation', [1033, 1200])
    ])
  ]
)
"""

    version_file.write_text(content, encoding="utf-8")
    return version_file

README_TEXT = f"""EarLoop {PROJECT_VERSION} — beta-сборка для Windows x64

Перед запуском
1. Полностью распакуйте ZIP-архив в отдельную папку.
2. Установите VB-Cable из drivers\\VBCABLE_Setup_x64.exe, если он ещё не установлен.
3. После установки драйвера перезагрузите Windows.
4. Убедитесь, что sample rate CABLE Output совпадает с конечным устройством вывода.

Запуск
1. Запустите EarLoop.exe.
2. Проверьте источник перехвата и устройство вывода на стартовом экране.
3. Создайте новый профиль и пройдите A/B-сравнение.
4. Сохраните понравившийся вариант под своим названием.

Логи и сообщения об ошибках
- В приложении: Настройки -> Диагностика -> Открыть папку с логами.
- Вручную: %APPDATA%\\EarLoop\\engine-runtime\\logs
- Issues: https://github.com/Parcart/EarLoop/issues
- Telegram: https://t.me/EarloopAudio

При сообщении об ошибке приложите:
- версию EarLoop: {PROJECT_VERSION};
- версию Windows;
- модель аудиоустройства;
- шаги воспроизведения;
- файлы из папки logs.

Важно
- Это beta-версия: возможны ошибки и изменения формата профилей.
- Не запускайте EarLoop.exe прямо из ZIP-архива.
- Не удаляйте файлы из распакованной папки приложения.
"""


def validate_project_versions() -> None:
    ui_version = read_json_version(UI_PACKAGE_JSON)
    desktop_version = read_json_version(DESKTOP_PACKAGE_JSON)
    ui_lock_version = read_json_version(UI_PACKAGE_LOCK)
    desktop_lock_version = read_json_version(DESKTOP_PACKAGE_LOCK)
    engine_version = read_project_version()
    versions = {
        "ui/package.json": ui_version,
        "ui/package-lock.json": ui_lock_version,
        "ui/desktop/package.json": desktop_version,
        "ui/desktop/package-lock.json": desktop_lock_version,
        "src/earloop/__init__.py": engine_version,
    }
    expected_versions = {
        "ui/package.json": NPM_PROJECT_VERSION,
        "ui/package-lock.json": NPM_PROJECT_VERSION,
        "ui/desktop/package.json": NPM_PROJECT_VERSION,
        "ui/desktop/package-lock.json": NPM_PROJECT_VERSION,
        "src/earloop/__init__.py": PROJECT_VERSION,
    }
    if versions != expected_versions:
        formatted = ", ".join(f"{name}={version!r}" for name, version in versions.items())
        raise RuntimeError(f"Версии компонентов не совпадают: {formatted}")
    print(f"== project version: display={PROJECT_VERSION} npm={NPM_PROJECT_VERSION} ==")


def run(cmd: list[str], cwd: Path | None = None) -> None:
    pretty_cwd = str(cwd or ROOT)
    print(f"\n>>> [{pretty_cwd}] {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd or ROOT, env=isolated_subprocess_env())
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_running_processes_for_path(path: Path) -> list[tuple[int, str]]:
    if sys.platform != "win32":
        return []

    escaped_path = str(path).replace("\\", "\\\\").replace("'", "''")
    command = (
        "Get-CimInstance Win32_Process "
        f"| Where-Object {{ $_.ExecutablePath -eq '{escaped_path}' }} "
        "| Select-Object ProcessId, Name "
        "| ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        env=isolated_subprocess_env(),
    )
    if result.returncode != 0 or not result.stdout.strip():
        return []

    try:
        payload = json.loads(result.stdout)
    except Exception:
        return []

    if isinstance(payload, dict):
        payload = [payload]

    processes: list[tuple[int, str]] = []
    for item in payload:
        try:
            processes.append((int(item["ProcessId"]), str(item["Name"])))
        except Exception:
            continue
    return processes


def find_running_processes_in_directory(path: Path) -> list[tuple[int, str]]:
    if sys.platform != "win32":
        return []

    escaped_root = f"{path.resolve()}\\".replace("'", "''")
    command = (
        "$ErrorActionPreference = 'SilentlyContinue'; "
        f"$root = '{escaped_root}'; "
        "Get-Process "
        "| Where-Object { $_.Path -and $_.Path.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase) } "
        "| Select-Object @{Name='ProcessId';Expression={$_.Id}}, @{Name='Name';Expression={$_.ProcessName}} "
        "| ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        env=isolated_subprocess_env(),
    )
    if result.returncode != 0 or not result.stdout.strip():
        return []

    try:
        payload = json.loads(result.stdout)
    except Exception:
        return []
    if isinstance(payload, dict):
        payload = [payload]

    processes: list[tuple[int, str]] = []
    for item in payload:
        try:
            processes.append((int(item["ProcessId"]), str(item["Name"])))
        except Exception:
            continue
    return processes


def ensure_executable_is_not_running(path: Path) -> None:
    processes = find_running_processes_for_path(path)
    if not processes:
        return
    process_list = ", ".join(f"{name} (PID {pid})" for pid, name in processes)
    raise RuntimeError(
        f"Файл занят запущенным процессом: {path}\n"
        f"Сейчас используют: {process_list}\n"
        "Закройте приложение EarLoop и worker-процессы, затем повторите сборку."
    )


def ensure_directory_is_not_in_use(path: Path) -> None:
    if not path.exists():
        return
    processes = find_running_processes_in_directory(path)
    if not processes:
        return
    process_list = ", ".join(f"{name} (PID {pid})" for pid, name in processes)
    raise RuntimeError(
        f"Папка сборки используется запущенными процессами: {path}\n"
        f"Сейчас используют: {process_list}\n"
        "В системном трее выберите EarLoop -> «Закрыть EarLoop полностью», "
        "затем повторите сборку."
    )


def remove_path(path: Path) -> None:
    if path.is_dir():
        ensure_directory_is_not_in_use(path)
        shutil.rmtree(path)
        if path.exists():
            raise RuntimeError(f"Не удалось полностью удалить старую папку сборки: {path}")
    elif path.exists():
        ensure_executable_is_not_running(path)
        path.unlink()


def copy_tree_contents(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Не найдена папка с драйверами: {source}")

    ensure_dir(destination)
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def ensure_unpacked_desktop_exists() -> None:
    desktop_exe = DESKTOP_UNPACKED_DIR / "EarLoop.exe"
    if not DESKTOP_UNPACKED_DIR.is_dir() or not desktop_exe.is_file():
        raise FileNotFoundError(
            f"Не найдена распакованная desktop-сборка: {desktop_exe}. "
            "Проверь electron-builder --dir output."
        )


def read_python_version(python_executable: Path) -> str:
    result = subprocess.run(
        [str(python_executable), "-c", "import sys; print(sys.version.split()[0])"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        env=isolated_subprocess_env(),
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Не удалось определить версию Python для {python_executable}: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def is_expected_python_version(python_executable: Path, expected_prefix: str) -> bool:
    try:
        version = read_python_version(python_executable)
    except Exception:
        return False
    return version.startswith(expected_prefix)


def resolve_managed_build_python(target: BuildTarget) -> Path:
    scripts_dir = "Scripts" if sys.platform == "win32" else "bin"
    return target.build_venv_dir / scripts_dir / ("python.exe" if sys.platform == "win32" else "python")


def resolve_system_python_for_version(version: str) -> Path:
    if sys.platform == "win32":
        launcher = shutil.which("py")
        if launcher:
            result = subprocess.run(
                [launcher, f"-{version}", "-c", "import sys; print(sys.executable)"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                env=isolated_subprocess_env(),
            )
            if result.returncode == 0 and result.stdout.strip():
                return Path(result.stdout.strip())
        raise FileNotFoundError(
            f"Не удалось найти системный Python {version} через launcher 'py'."
        )

    for candidate in (
        Path(shutil.which(f"python{version}") or ""),
        Path(shutil.which("python3") or ""),
        Path(shutil.which("python") or ""),
    ):
        if candidate and candidate.exists() and is_expected_python_version(candidate, version):
            return candidate

    raise FileNotFoundError(f"Не удалось найти системный Python {version}.")


def resolve_build_python(target: BuildTarget) -> Path:
    override_value = os.environ.get(target.build_python_env_var, "").strip()
    if override_value:
        return Path(override_value)
    return resolve_managed_build_python(target)


def ensure_requirements_files_exist(target: BuildTarget) -> None:
    missing_files = [path for path in (target.runtime_requirements, target.build_requirements) if not path.exists()]
    if missing_files:
        missing = ", ".join(str(path) for path in missing_files)
        raise FileNotFoundError(f"Не найдены requirements-файлы для {target.label}: {missing}")


def ensure_build_venv(target: BuildTarget, build_python: Path) -> None:
    if build_python != resolve_managed_build_python(target):
        if not build_python.exists():
            raise FileNotFoundError(
                f"Interpreter from {target.build_python_env_var} not found: {build_python}"
            )
        version = read_python_version(build_python)
        print(f"== using {target.label} packaging interpreter: {build_python} (Python {version}) ==")
        if not version.startswith(target.preferred_python_version):
            raise RuntimeError(
                f"{target.label} override interpreter has wrong version: expected {target.preferred_python_version}, got {version}"
            )
        return

    system_python = resolve_system_python_for_version(target.preferred_python_version)
    recreate = False
    if build_python.exists():
        current_version = read_python_version(build_python)
        if not current_version.startswith(target.preferred_python_version):
            print(
                f"== recreating {target.label} packaging env: "
                f"found Python {current_version}, need {target.preferred_python_version} =="
            )
            recreate = True
    elif target.build_venv_dir.exists():
        recreate = True

    if recreate:
        remove_path(target.build_venv_dir)

    if build_python.exists():
        print(f"== reusing {target.label} packaging env: {build_python} (Python {read_python_version(build_python)}) ==")
        return

    print(f"== creating {target.label} packaging env with Python {target.preferred_python_version} ==")
    run([str(system_python), "-m", "venv", str(target.build_venv_dir)])
    created_version = read_python_version(build_python)
    if not created_version.startswith(target.preferred_python_version):
        raise RuntimeError(
            f"{target.label} packaging env created with wrong Python version: expected {target.preferred_python_version}, got {created_version}"
        )


def install_packaging_requirements(target: BuildTarget, build_python: Path) -> None:
    ensure_requirements_files_exist(target)
    print(
        f"== using {target.label} packaging interpreter: {build_python} "
        f"(Python {read_python_version(build_python)}) =="
    )
    run([str(build_python), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(build_python), "-m", "pip", "install", "-r", str(target.runtime_requirements)])
    run([str(build_python), "-m", "pip", "install", "-r", str(target.build_requirements)])


def run_dependency_sanity_check(target: BuildTarget, build_python: Path) -> None:
    modules = ", ".join(repr(module) for module in target.sanity_modules)
    sanity_script = (
        "import importlib, sys, traceback\n"
        f"required = [{modules}]\n"
        "missing = []\n"
        "for name in required:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except Exception:\n"
        "        missing.append(f'{name}:\\n{traceback.format_exc()}')\n"
        "if missing:\n"
        "    raise SystemExit('Missing critical packaging deps:\\n' + '\\n'.join(missing))\n"
        "print('Packaging deps OK')\n"
        "print('Packaging Python version:', sys.version.split()[0])\n"
    )
    print(f"== running {target.label} dependency sanity check ==")
    result = subprocess.run(
        [str(build_python), "-c", sanity_script],
        cwd=ROOT,
        env=isolated_subprocess_env(),
    )
    if result.returncode != 0:
        raise RuntimeError(f"{target.label} dependency sanity check failed")


def repair_managed_build_venv(target: BuildTarget, build_python: Path) -> None:
    if build_python != resolve_managed_build_python(target):
        raise RuntimeError(
            f"Cannot automatically repair interpreter supplied through "
            f"{target.build_python_env_var}: {build_python}"
        )

    print(
        f"== dependency import failed; recreating {target.label} packaging env once =="
    )
    remove_path(target.build_venv_dir)
    ensure_build_venv(target, build_python)
    install_packaging_requirements(target, build_python)


def clean() -> None:
    print("== Cleaning old build artifacts ==")
    remove_path(BACKEND_DIST_DIR)
    remove_path(DESKTOP_DIST_DIR)
    remove_path(FINAL_DIR)
    remove_path(FINAL_ZIP_PATH)
    if LEGACY_FINAL_DIR != FINAL_DIR:
        remove_path(LEGACY_FINAL_DIR)
    if LEGACY_FINAL_ZIP != FINAL_ZIP_PATH:
        remove_path(LEGACY_FINAL_ZIP)
    remove_path(PYINSTALLER_BUILD_DIR)
    remove_path(DESKTOP_BACKEND_STAGING_DIR)
    remove_path(LEGACY_BUILD_VENV_DIR)


def build_ui() -> None:
    print("== Building UI ==")
    run(["npm.cmd", "run", "build"], cwd=UI_DIR)


def build_worker_target(target: BuildTarget) -> None:
    print(f"== Building {target.label} ==")
    ensure_dir(BACKEND_DIST_DIR)
    ensure_dir(target.pyinstaller_work_dir)
    ensure_executable_is_not_running(target.exe_path)

    build_python = resolve_build_python(target)
    ensure_build_venv(target, build_python)
    install_packaging_requirements(target, build_python)
    try:
        run_dependency_sanity_check(target, build_python)
    except RuntimeError:
        repair_managed_build_venv(target, build_python)
        run_dependency_sanity_check(target, build_python)

    icon_path = resolve_earloop_icon()
    version_file = create_worker_version_file(target)

    pyinstaller_cmd = [
        str(build_python),
        "-m",
        "PyInstaller",
        str(target.entrypoint),
        "--noconfirm",
        "--distpath",
        str(BACKEND_DIST_DIR),
        "--workpath",
        str(target.pyinstaller_work_dir),
        "--specpath",
        str(target.pyinstaller_work_dir),
        "--paths",
        str(ROOT / "src"),
        "--name",
        target.dist_name,
        "--icon",
        str(icon_path),
        "--version-file",
        str(version_file),
    ]
    if target is ML_TARGET:
        pyinstaller_cmd.extend([
            "--paths",
            str(ROOT / "research" / "earloop_personalization_cli"),
            "--paths",
            str(ROOT / "research" / "earloop_personalization_cli" / "vendor"),
            "--add-data",
            f"{ROOT / 'src' / 'earloop' / 'resources' / 'models'}{os.pathsep}earloop/resources/models",
            "--hidden-import",
            "earloop_cli.mapper_runtime",
            "--hidden-import",
            "earloop_cli.profile_manager",
            "--hidden-import",
            "earloop_cli.strategy",
            "--hidden-import",
            "personalization.contract_pair_generator",
            "--hidden-import",
            "personalization.contract_feedback",
            "--hidden-import",
            "personalization.preference_model",
            "--hidden-import",
            "personalization.preference_update",
        ])

    run(pyinstaller_cmd, cwd=ROOT)

    if not target.bundle_dir.is_dir():
        raise FileNotFoundError(f"Не найдена bundle directory для {target.label}: {target.bundle_dir}")
    if not target.exe_path.exists():
        raise FileNotFoundError(f"Не найден exe для {target.label}: {target.exe_path}")


def stage_backend_for_electron() -> None:
    print("== Staging backend workers for Electron ==")
    remove_path(DESKTOP_BACKEND_STAGING_DIR)
    ensure_dir(DESKTOP_BACKEND_STAGING_DIR)
    for target in BUILD_TARGETS:
        shutil.copytree(target.bundle_dir, target.desktop_stage_dir, dirs_exist_ok=True)
        if not target.desktop_stage_exe.exists():
            raise FileNotFoundError(
                f"Не найден staged exe для {target.label}: {target.desktop_stage_exe}"
            )


def build_desktop() -> None:
    print("== Building Electron desktop app ==")
    run(["npm.cmd", "install"], cwd=DESKTOP_DIR)
    run(["npm.cmd", "run", "build"], cwd=DESKTOP_DIR)


def create_final_package() -> Path:
    print("== Creating final tester package ==")

    ensure_dir(RELEASE_DIR)
    ensure_dir(FINAL_DIR)
    ensure_dir(FINAL_APP_DIR)

    ensure_dir(FINAL_APP_DIR / "data")
    ensure_dir(FINAL_APP_DIR / "logs")
    ensure_dir(FINAL_APP_DIR / "drivers")

    ensure_unpacked_desktop_exists()

    copy_tree_contents(DESKTOP_UNPACKED_DIR, FINAL_APP_DIR)
    copy_tree_contents(DRIVER_DIST_DIR, FINAL_APP_DIR / "drivers")

    if not (FINAL_APP_DIR / "EarLoop.exe").is_file():
        raise FileNotFoundError(
            f"Не найден запускаемый файл в итоговой папке: "
            f"{FINAL_APP_DIR / 'EarLoop.exe'}"
        )

    if not (FINAL_APP_DIR / PACKAGED_MAPPER_MODEL).is_file():
        raise FileNotFoundError(
            f"Production mapper model отсутствует в итоговой сборке: "
            f"{FINAL_APP_DIR / PACKAGED_MAPPER_MODEL}"
        )

    readme_path = FINAL_APP_DIR / "README.txt"
    readme_path.write_text(README_TEXT, encoding="utf-8")

    archive_path = shutil.make_archive(
        str(FINAL_ZIP_BASE),
        "zip",
        root_dir=RELEASE_DIR,
        base_dir=FINAL_DIR.name,
    )

    if Path(archive_path) != FINAL_ZIP_PATH:
        raise RuntimeError(
            f"Неожиданное имя итогового ZIP: {archive_path}; "
            f"ожидалось {FINAL_ZIP_PATH}"
        )

    with zipfile.ZipFile(archive_path) as archive:
        names = {
            name.replace("\\", "/")
            for name in archive.namelist()
        }

        archive_app_root = (
            f"{FINAL_DIR.name}/EarLoop"
        )

        expected_exe = f"{archive_app_root}/EarLoop.exe"
        expected_model = (
            f"{archive_app_root}/{PACKAGED_MAPPER_MODEL.as_posix()}"
        )

        if expected_exe not in names:
            raise RuntimeError(
                f"EarLoop.exe отсутствует в ZIP: ожидался {expected_exe}"
            )

        if expected_model not in names:
            raise RuntimeError(
                "Production mapper model не попал в итоговый ZIP"
            )

    return Path(archive_path)


def main() -> None:
    sync_project_versions()
    if "--sync-version-only" in sys.argv[1:]:
        validate_project_versions()
        return
    print(f"Project root: {ROOT}")
    validate_project_versions()
    print(f"Requirements dir: {REQUIREMENTS_DIR}")
    for target in BUILD_TARGETS:
        print(
            f"{target.label}: preferred Python {target.preferred_python_version}, "
            f"env var override {target.build_python_env_var}"
        )

    clean()
    build_ui()
    for target in BUILD_TARGETS:
        build_worker_target(target)
    stage_backend_for_electron()
    build_desktop()
    archive_path = create_final_package()

    print("\n== Done ==")
    for target in BUILD_TARGETS:
        print(f"{target.label} bundle: {target.bundle_dir}")
        print(f"{target.label} exe:    {target.exe_path}")
        print(f"{target.label} staged: {target.desktop_stage_exe}")
    print(f"Desktop unpacked: {DESKTOP_UNPACKED_DIR}")
    print(f"Final folder: {FINAL_DIR}")
    print(f"Final zip:    {archive_path}")


if __name__ == "__main__":
    main()
