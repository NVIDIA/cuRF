# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write a self-contained copy of a review page, with every PNG embedded.

    python scripts/inline_page.py RUN_DIR/review/index.html [OUTPUT.html]

index.html loads its images from files beside it, which viewers that open the page alone
(without its directory) cannot reach. This writes index-standalone.html (or OUTPUT.html) next
to it: each <img src='X.png'> becomes a data URI, and each link to a PNG becomes a click that
shows the image full size in an overlay (click again to close) instead of following a relative
path. The ship-sea, wake and rural-scene reviews use this tool too.
"""

from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

LINKED_IMAGE = re.compile(r"<a href='([^']+\.png)'>(<img [^>]*>)</a>")
IMAGE_SOURCE = re.compile(r"src='([^']+\.png)'")

OVERLAY = """
<style>
  #zoom { display: none; position: fixed; inset: 0; background: rgba(0, 0, 0, 0.85);
          align-items: center; justify-content: center; z-index: 10; cursor: zoom-out; overflow: auto; }
  #zoom img { max-width: 96vw; max-height: 96vh; width: auto; }
  img.zoomable { cursor: zoom-in; }
</style>
<div id='zoom' onclick="this.style.display='none'"><img alt='full size'></div>
<script>
  document.addEventListener('click', (event) => {
    const image = event.target.closest('img.zoomable');
    if (!image) return;
    const zoom = document.getElementById('zoom');
    zoom.querySelector('img').src = image.src;
    zoom.style.display = 'flex';
  });
</script>
"""


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    page = Path(argv[1])
    output = Path(argv[2]) if len(argv) == 3 else page.with_name("index-standalone.html")
    folder = page.parent
    cache: dict[str, str] = {}

    def data_uri(name: str) -> str:
        if name not in cache:
            encoded = base64.b64encode((folder / name).read_bytes()).decode("ascii")
            cache[name] = f"data:image/png;base64,{encoded}"
        return cache[name]

    html = page.read_text(encoding="utf-8")
    html = LINKED_IMAGE.sub(lambda m: m.group(2).replace("<img ", "<img class='zoomable' ", 1), html)
    html = IMAGE_SOURCE.sub(lambda m: f"src='{data_uri(m.group(1))}'", html)
    html = html.replace("</body>", OVERLAY + "</body>") if "</body>" in html else html + OVERLAY
    output.write_text(html, encoding="utf-8")
    left = re.findall(r"(?:src|href)='[^':]+\.png'", html)
    print(f"{output}: {len(cache)} images embedded, {output.stat().st_size / 1e6:.1f} MB, "
          f"{len(left)} relative PNG references left")
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
