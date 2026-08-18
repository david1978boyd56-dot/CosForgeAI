#!/usr/bin/env bash
# Download a test photo from Wikimedia Commons and record its attribution.
#
# There is deliberately NO baked-in default image. A body-measurement prototype that ships
# pointing at a specific real person's photo is a bad default even where the licence allows it,
# so you choose the image and this script records who to credit.
#
# Usage:
#   scripts/fetch_sample_photo.sh 'https://commons.wikimedia.org/wiki/File:Example.jpg' [outname]
#
# What makes a photo work here (see also docs/TAPE_PROTOCOL.md):
#   - one person, whole body including feet, >=10% margin top and bottom
#   - front-facing, camera level at chest height, 2.5-3.5 m away
#   - arms abducted 20-30 degrees (NOT hanging against the torso - see FM-15)
#   - plain wall >=1 m behind the subject (FM-09: depth separation)
#   - portrait orientation, tall enough that the torso spans a few hundred pixels

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAGE_URL="${1:-}"
OUT_NAME="${2:-sample.jpg}"

if [[ -z "$PAGE_URL" ]]; then
  echo "usage: $0 <commons-file-page-url> [output-filename]" >&2
  echo "example: $0 'https://commons.wikimedia.org/wiki/File:Foo.jpg' sample.jpg" >&2
  exit 1
fi

TITLE="File:${PAGE_URL##*File:}"
TITLE="${TITLE//_/ }"

echo "querying Commons for: $TITLE"
META="$(curl -s --max-time 30 -G 'https://commons.wikimedia.org/w/api.php' \
  --data-urlencode 'action=query' \
  --data-urlencode 'format=json' \
  --data-urlencode "titles=$TITLE" \
  --data-urlencode 'prop=imageinfo' \
  --data-urlencode 'iiprop=url|size|extmetadata')"

read -r URL WIDTH HEIGHT LICENCE ARTIST CREDIT <<<"$(printf '%s' "$META" | python3 -c '
import json, re, sys
d = json.load(sys.stdin)
pages = (d.get("query", {}).get("pages") or {})
for p in pages.values():
    ii = (p.get("imageinfo") or [None])[0]
    if not ii:
        sys.exit("image not found - check the URL")
    em = ii.get("extmetadata", {})
    def field(k, default="unknown"):
        v = em.get(k, {}).get("value", default)
        return re.sub("<[^>]+>", "", str(v)).strip().replace(" ", "_") or default
    print(ii["url"], ii.get("width", 0), ii.get("height", 0),
          field("LicenseShortName"), field("Artist"), field("Credit"))
    break
')"

if [[ -z "${URL:-}" ]]; then
  echo "could not resolve an image URL" >&2
  exit 1
fi

mkdir -p "$ROOT/data/photos"
DEST="$ROOT/data/photos/$OUT_NAME"
echo "downloading ${WIDTH}x${HEIGHT} -> $DEST"
curl -L --progress-bar -o "$DEST" "$URL"

ATTR="$ROOT/data/photos/ATTRIBUTION.md"
[[ -f "$ATTR" ]] || printf '# Test photo attribution\n\nImages fetched by scripts/fetch_sample_photo.sh. Not committed (data/photos is gitignored),\nbut credit is recorded here so it travels with the project.\n\n' > "$ATTR"
{
  printf -- '- **%s**\n' "$OUT_NAME"
  printf -- '  - source: %s\n' "$PAGE_URL"
  printf -- '  - licence: %s\n' "${LICENCE//_/ }"
  printf -- '  - author: %s\n' "${ARTIST//_/ }"
  printf -- '  - credit: %s\n' "${CREDIT//_/ }"
  printf -- '  - size: %sx%s\n\n' "$WIDTH" "$HEIGHT"
} >> "$ATTR"

echo
echo "saved     : $DEST"
echo "licence   : ${LICENCE//_/ }"
echo "author    : ${ARTIST//_/ }"
echo "attribution appended to data/photos/ATTRIBUTION.md"
echo
echo "next: check it is usable before spending a fal.ai call —"
echo "  .venv-pose/bin/python python/pose_landmarks.py --image data/photos/$OUT_NAME --subject sample"
echo "  npm run validate -- --subject sample"
