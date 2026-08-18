#!/usr/bin/env bash
# One-command bootstrap. Idempotent - safe to re-run; it skips whatever is already done.
#
#   ./scripts/setup.sh
#
# Downloads ~2.7 GB (a 1.9 GB Depth Pro checkpoint + PyTorch) and takes 5-15 minutes on a fast
# connection. macOS + Apple Silicon only: Depth Pro runs on PyTorch's MPS backend, which does not
# exist on Windows or Linux. See README "Running on other platforms".

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CHECKPOINT_URL="https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt"
CHECKPOINT_BYTES=1904446787
CHECKPOINT="vendor/ml-depth-pro/checkpoints/depth_pro.pt"

say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[33m    ! %s\033[0m\n' "$*"; }
ok()   { printf '\033[32m    ✓ %s\033[0m\n' "$*"; }

# ---------------------------------------------------------------- prerequisites
say "Checking prerequisites"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  warn "This is built for macOS on Apple Silicon. Depth Pro needs PyTorch MPS."
  warn "Everything except stage 3 will still work; see README 'Running on other platforms'."
fi

MISSING=()
command -v node    >/dev/null 2>&1 || MISSING+=("node")
command -v npm     >/dev/null 2>&1 || MISSING+=("npm")
command -v git     >/dev/null 2>&1 || MISSING+=("git")
command -v curl    >/dev/null 2>&1 || MISSING+=("curl")

PY312="$(command -v python3.12 || true)"
[[ -z "$PY312" && -x /opt/homebrew/bin/python3.12 ]] && PY312=/opt/homebrew/bin/python3.12
[[ -z "$PY312" ]] && MISSING+=("python3.12")

if (( ${#MISSING[@]} )); then
  warn "missing: ${MISSING[*]}"
  echo
  echo "  brew install node python@3.12"
  echo
  echo "Python 3.12 specifically: Depth Pro pins numpy<2, and numpy 1.26.4 has no cp313"
  echo "macOS-arm64 wheel, so 3.12 is the ceiling. 3.13+ will fail to resolve."
  exit 1
fi

NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
if (( NODE_MAJOR < 22 )); then
  warn "node $(node --version) is too old; need >=22.6 for native TypeScript execution"
  exit 1
fi
ok "node $(node --version), $("$PY312" --version), git, curl"

# ---------------------------------------------------------------- node deps
say "Installing Node dependencies"
if [[ -d node_modules ]]; then
  ok "node_modules present (delete it and re-run to force a clean install)"
else
  npm install
  ok "installed"
fi

# ---------------------------------------------------------------- python venvs
# Two venvs on purpose: MediaPipe wants numpy 2.x, Depth Pro pins numpy<2.
# One environment cannot satisfy both.
say "Creating .venv-pose (MediaPipe)"
if [[ -x .venv-pose/bin/python ]]; then
  ok "already exists"
else
  "$PY312" -m venv .venv-pose
  .venv-pose/bin/pip install -q --upgrade pip
  .venv-pose/bin/pip install -q mediapipe pillow
  ok "mediapipe $(.venv-pose/bin/python -c 'import mediapipe; print(mediapipe.__version__)' 2>/dev/null)"
fi

say "Cloning Apple Depth Pro"
if [[ -d vendor/ml-depth-pro/.git ]]; then
  ok "already cloned"
else
  git clone --depth 1 https://github.com/apple/ml-depth-pro vendor/ml-depth-pro
  ok "cloned"
fi

say "Creating .venv-depth (PyTorch + Depth Pro)"
if [[ -x .venv-depth/bin/python ]]; then
  ok "already exists"
else
  "$PY312" -m venv .venv-depth
  .venv-depth/bin/pip install -q --upgrade pip
  .venv-depth/bin/pip install -q -e vendor/ml-depth-pro
  ok "torch $(.venv-depth/bin/python -c 'import torch; print(torch.__version__)' 2>/dev/null)"
fi

# ---------------------------------------------------------------- checkpoint
say "Fetching the Depth Pro checkpoint (1.9 GB)"
mkdir -p "$(dirname "$CHECKPOINT")"
if [[ -f "$CHECKPOINT" ]] && [[ "$(stat -f%z "$CHECKPOINT" 2>/dev/null || stat -c%s "$CHECKPOINT")" == "$CHECKPOINT_BYTES" ]]; then
  ok "already present and the right size"
else
  # The repo's own get_pretrained_models.sh uses wget, which macOS does not ship.
  curl -L --progress-bar -o "$CHECKPOINT" "$CHECKPOINT_URL"
  ACTUAL="$(stat -f%z "$CHECKPOINT" 2>/dev/null || stat -c%s "$CHECKPOINT")"
  if [[ "$ACTUAL" != "$CHECKPOINT_BYTES" ]]; then
    warn "size mismatch: got $ACTUAL, expected $CHECKPOINT_BYTES - download may be truncated"
    exit 1
  fi
  ok "verified $ACTUAL bytes"
fi

# ---------------------------------------------------------------- env
say "Environment file"
if [[ -f .env ]]; then
  ok ".env exists"
else
  cp .env.example .env
  ok "created .env from .env.example"
fi
grep -qE '^FAL_KEY=.+' .env && ok "FAL_KEY is set" || warn "FAL_KEY is EMPTY - stages 2 and 4 will not run. Get one at https://fal.ai/dashboard/keys"

# ---------------------------------------------------------------- verify
say "Verifying"
npm run --silent selftest >/dev/null 2>&1 && ok "geometry self-test passes" || warn "geometry self-test FAILED"

cat <<'EOF'

Setup complete. Try these, in order:

  npm run selftest                    # geometry, no network, no cost
  npm run stage3 -- --smoke --image vendor/ml-depth-pro/data/example.jpg
                                      # Depth Pro on MPS, ~3 s

Then, with a photo of your own in data/photos/ :

  npm run stage1   -- --image data/photos/you.jpg --subject me
  npm run validate -- --subject me    # go/no-go before spending money
  npm run stage2   -- --subject me    # ~$0.02, needs FAL_KEY
  npm run probe    -- --subject me    # READ THIS - see README
  npm run stage3   -- --subject me
  npm run stage4   -- --subject me --height-cm 183

Read README.md first, and AGENTS.md if you are an AI assistant picking this up.
EOF
