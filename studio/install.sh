#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
# Installs SoL-Studio + solpi-visual v2 from this checkout: Python 3.12+ venv (auto-uses uv if system python3 < 3.12),
# Node.js packages, Chromium (or system Chrome/Chromium with SKIP_BROWSER=1), and ~/.local/bin/solstudio.
#
#   ./install.sh                 installs Python 3.12+ venv, npm deps, Playwright Chromium, and solstudio CLI
#   SKIP_BROWSER=1 ./install.sh  skip downloading Chromium (uses PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH or system Chrome)
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
bin_dir="${BIN_DIR:-$HOME/.local/bin}"
marker="# Installed by SoL-Studio install.sh"
dest="$bin_dir/solstudio"

if [ $# -gt 0 ]; then
    sed -n '4,8p' "$0" | sed 's/^# \{0,1\}//'
    case "$1" in -h|--help) exit 0 ;; *) exit 2 ;; esac
fi
for tool in node npm; do
    command -v "$tool" >/dev/null || { echo "$tool is not on PATH" >&2; exit 1; }
done
if [ -e "$dest" ] && ! grep -qF "$marker" "$dest"; then
    echo "$dest exists and was not installed by this script; remove it first" >&2
    exit 1
fi

cd "$root"
if [ ! -x .venv/bin/python ]; then
    if command -v python3 >/dev/null && python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
        python3 -m venv .venv
    elif command -v uv >/dev/null; then
        uv venv --python 3.12 .venv
    else
        echo "SoL-Studio needs Python 3.12+ (or uv on PATH to provision Python 3.12)" >&2
        exit 1
    fi
fi

if command -v uv >/dev/null && [ ! -x .venv/bin/pip ]; then
    uv pip install --python .venv/bin/python -r requirements.txt
else
    .venv/bin/python -m pip install -r requirements.txt
fi
npm ci --ignore-scripts
[ -n "${SKIP_BROWSER:-}" ] || npx playwright install chromium

mkdir -p "$bin_dir"
printf '#!/bin/bash\n%s\nexec %q "$@"\n' "$marker" "$root/bin/solstudio" > "$dest"
chmod 755 "$dest"
echo "installed $dest (runs $root/bin/solstudio)"
case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *) echo "note: $bin_dir is not on PATH" ;;
esac
