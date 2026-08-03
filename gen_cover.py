"""Generate Building Tabular AI cover(s) in the Hands-On AI Science Series house style
(matching Building Vision AI). Batch of 4 variants with Imagen 4."""
import json, sys
from pathlib import Path
from google import genai
from google.genai import types

config = json.loads(Path.home().joinpath(".gemini-imagegen.json").read_text())
client = genai.Client(api_key=config["api_key"])

PROMPT = """
Professional Kindle and print book cover, tall portrait orientation, deep dark navy-blue
background with a soft lighter-blue radial glow in the center.

Central emblem, reading from bottom to top: at the very bottom, a luminous spreadsheet and
data-table grid of neat rows and columns with glowing teal and amber cells. The grid rises as
a column of light into a glowing wireframe network of interconnected nodes and a small branching
decision tree. At the top of that light column, a majestic photorealistic owl in flight with
wings fully spread and sharp intelligent amber eyes, glowing softly, positioned in the upper
middle of the cover. The emblem symbolizes structured data rising through a network into a wise
owl representing decision intelligence. Teal and warm amber accent light, cinematic, atmospheric,
symmetrical, with generous dark negative space.

Clean sans-serif lettering on the cover:
Large bold white uppercase title at the top: BUILDING TABULAR AI
Smaller light blue-gray line just below the title: From Structured Data to Decision Intelligence
White line at the very bottom center: Alexander Apartsin and Yehudit Aperstein

In the bottom-right corner, a circular embossed metallic gold seal badge with the words
HANDS-ON AI SCIENCE curved around the top and SERIES at the bottom, and a four-pointed gold star
in the center.

Photorealistic illustration, premium book-cover quality, no borders, no watermark, no extra text.
"""

model = "imagen-4.0-generate-001"
print("Generating 4 variants with", model)
resp = client.models.generate_images(
    model=model, prompt=PROMPT,
    config=types.GenerateImagesConfig(
        number_of_images=4, aspect_ratio="9:16",
        output_mime_type="image/jpeg", output_compression_quality=92,
    ),
)
if not resp.generated_images:
    print("ERROR: no images"); sys.exit(1)

outdir = Path("assets/cover_variants"); outdir.mkdir(parents=True, exist_ok=True)
for i, gi in enumerate(resp.generated_images, 1):
    p = outdir / f"cover_v{i}.jpg"
    p.write_bytes(gi.image.image_bytes)
    print("Saved", p)
print("DONE")
