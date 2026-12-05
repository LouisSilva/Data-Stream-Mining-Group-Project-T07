import pymupdf
from pptx import Presentation
from pptx.util import Inches
from io import BytesIO

pdf = pymupdf.open("presentation.pdf")
ppt = Presentation()

ppt.slide_width = Inches(13.333)
ppt.slide_height = Inches(7.5)

for page in pdf:
    image = page.get_pixmap(dpi=300)
    slide = ppt.slides.add_slide(ppt.slide_layouts[6])

    slide.shapes.add_picture(
        BytesIO(image.tobytes("png")),
        0, 0,
        width=ppt.slide_width,
        height=ppt.slide_height
    )

ppt.save("presentation.pptx")
