"""Generate candidate room photos for the user study (room 2 paired with assets/room.jpg, and a practice room).

Text-to-image with FLUX 3 Image Klein on one GPU; several seeds per prompt, saved to outputs/rooms/ with a contact
sheet. Pick the best by eye and copy it to assets/ (room2.jpg, practice.jpg).
Run:  scripts/slurm/submit.sh [--premium] exp rooms
"""
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "rooms"
W, H = 1024, 576
SEEDS = [11, 22, 33, 44]
LOOK = ("Photorealistic interior photograph, wide-angle 16:9, eye level, natural late-afternoon sunlight, "
        "soft realistic shadows, lived-in but tidy, no people, no text.")
# room2 mirrors room 1's editable objects (desk, desk chair, desk lamp, bed, bedside lamp, potted plant, rug)
# so both rooms offer the same kinds of edits; the layout, palette and city differ so it is a different room.
PROMPTS = {
    "room2": ("A small one-room studio apartment bedroom seen from the doorway. On the left, a white desk against the "
              "wall with a black metal desk lamp, a few books and a laptop; an upholstered grey desk chair in front of "
              "it. A tall potted fiddle-leaf fig in a woven basket beside the desk. On the right, a double bed with "
              "light blue bedding and a mustard throw, a small round bedside table with a ceramic table lamp. A "
              "striped flat-weave rug on light grey floor tiles. A large window in the back wall with sheer white "
              "curtains and a view of low rooftops. Cool white walls, one framed poster. " + LOOK),
    "room2b": ("A compact bedroom in a modern apartment. In the back corner a dark wood desk with a brass desk lamp and "
               "an office chair with a black seat; a potted snake plant on the floor next to it. A single bed along "
               "the right wall with sage green linen bedding and a knitted cushion, a wooden nightstand with a fabric "
               "shade bedside lamp. A round jute rug on a pale oak floor. A window with roller blinds half open, trees "
               "outside. Light grey walls, a small shelf with books. " + LOOK),
    "practice": ("A small living room. A three-seat sofa in beige fabric against the left wall, a low wooden coffee "
                 "table in front of it, a tall floor lamp with a white shade beside the sofa, an armchair on the "
                 "right, a potted monstera by the window, a rectangular wool rug. A window with linen curtains. "
                 "White walls with one framed print. " + LOOK),
}


def main():
    from diffusers import ModularPipeline
    pipe = ModularPipeline.from_pretrained("black-forest-labs/flux-3-image-klein")
    pipe.load_components(dtype=torch.bfloat16)
    pipe.to("cuda:0")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompts.json").write_text(json.dumps(PROMPTS, indent=1))
    for name, prompt in PROMPTS.items():
        tiles = []
        for s in SEEDS:
            img = pipe(prompt=prompt, height=H, width=W, generator=torch.Generator().manual_seed(s), output="images")[0]
            img.save(OUT / f"{name}_s{s}.png")
            tiles.append((s, img))
            print(f"[rooms] {name} seed {s}", flush=True)
        sheet = Image.new("RGB", (W * 2, H * 2), "white")
        for i, (s, img) in enumerate(tiles):
            sheet.paste(img, ((i % 2) * W, (i // 2) * H))
            ImageDraw.Draw(sheet).text(((i % 2) * W + 12, (i // 2) * H + 12), f"seed {s}", fill=(255, 0, 0))
        sheet.resize((W, H)).save(OUT / f"{name}_sheet.jpg", quality=90)


if __name__ == "__main__":
    main()
