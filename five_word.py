"""Small OOXML writer for the illustrated policy report."""

from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image


W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG = 'http://schemas.openxmlformats.org/package/2006/relationships'
WP = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
DRAW = 'http://schemas.openxmlformats.org/drawingml/2006/main'
PIC = 'http://schemas.openxmlformats.org/drawingml/2006/picture'
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'


def chars(value):
    return escape(str(value), quote=False)


def math_text(value):
    return f'<m:r><m:t xml:space="preserve">{chars(value)}</m:t></m:r>'


def math_sub(base, subscript):
    return f'<m:sSub><m:e>{math_text(base)}</m:e><m:sub>{math_text(subscript)}</m:sub></m:sSub>'


def math_fraction(numerator, denominator):
    return f'<m:f><m:num>{numerator}</m:num><m:den>{denominator}</m:den></m:f>'


def run(value, bold=False):
    if '**' in value:
        return ''.join(run(p, bold or i%2==1) for i,p in enumerate(value.split('**')))
    formatting = '<w:rPr><w:b/></w:rPr>' if bold else ''
    return f'<w:r>{formatting}<w:t xml:space="preserve">{chars(value)}</w:t></w:r>'


def paragraph(value, style='Normal', *, bold=False, center=False, keep=False):
    align = '<w:jc w:val="center"/>' if center else ''
    keep_next = '<w:keepNext/>' if keep else ''
    body = '<w:r><w:br/></w:r>'.join(run(line, bold) for line in str(value).split('\n'))
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{keep_next}{align}</w:pPr>{body}</w:p>'


def style(key, name, *, size, before=0, after=0, color='173042', bold=False, line=305, level=None):
    properties = f'<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/>'
    if level is not None:
        properties = '<w:keepNext/><w:keepLines/>' + properties + f'<w:outlineLvl w:val="{level}"/>'
    default = ' w:default="1"' if key == 'Normal' else ''
    return (f'<w:style w:type="paragraph"{default} w:styleId="{key}"><w:name w:val="{name}"/>'
            f'<w:qFormat/><w:pPr>{properties}</w:pPr><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" '
            f'w:eastAsia="Microsoft YaHei"/>{"<w:b/>" if bold else ""}'
            f'<w:color w:val="{color}"/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
            '<w:lang w:val="en-US" w:eastAsia="zh-CN"/>'
            '</w:rPr></w:style>')


class Document:
    def __init__(self, title, compact=False):
        self.title = title
        self.compact = compact
        self.content, self.images = [], []

    def p(self, value, role='Normal'):
        self.content.append(paragraph(value, role))

    def heading(self, value, level=1):
        self.p(value, f'Heading{level}')

    def equation(self, expression):
        self.content.append(f'<w:p><w:pPr><w:spacing w:before="70" w:after="130"/>'
                            f'<w:jc w:val="center"/></w:pPr><m:oMath>{expression}</m:oMath></w:p>')

    def image(self, filename, caption, width=6.2):
        path = Path(filename)
        index = len(self.images) + 1
        self.images.append(path)
        with Image.open(path) as image:
            image_width, image_height = image.size
        cx = round(width * 914400)
        cy = round(cx * image_height / image_width)
        self.content.append(f'''<w:p><w:pPr><w:keepNext/><w:jc w:val="center"/></w:pPr><w:r><w:drawing>
<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>
<wp:docPr id="{index}" name="Figure {index}"/><a:graphic><a:graphicData uri="{PIC}">
<pic:pic><pic:nvPicPr><pic:cNvPr id="{index}" name="Figure {index}"/><pic:cNvPicPr/></pic:nvPicPr>
<pic:blipFill><a:blip r:embed="rIdImage{index}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>
</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>''')
        self.p(caption, 'Caption')

    def table(self, headings, rows, widths, *, caption=None, emphasize=()):
        if caption:
            self.content.append(paragraph(caption, 'Caption', keep=True))
        widths = tuple(widths)
        if any(len(row) != len(widths) for row in (headings, *rows)):
            raise ValueError('Table coordinates do not align')
        borders = ''.join(f'<w:{edge} w:val="single" w:sz="5" w:color="CBD6DE"/>'
                          for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'))
        grid = ''.join(f'<w:gridCol w:w="{width}"/>' for width in widths)
        out = [f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/>'
               f'<w:tblBorders>{borders}</w:tblBorders><w:tblLayout w:type="fixed"/>'
               '<w:tblCellMar><w:top w:w="39" w:type="dxa"/><w:left w:w="70" w:type="dxa"/>'
               '<w:bottom w:w="39" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar>'
               f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
        for n, row in enumerate((headings, *rows)):
            out.append('<w:tr><w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if n == 0 else '') + '</w:trPr>')
            fill = '245668' if n == 0 else 'E2F0F0' if n - 1 in emphasize else 'F3F7F9' if n % 2 == 0 else 'FFFFFF'
            for i, (value, width) in enumerate(zip(row, widths, strict=True)):
                out.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/><w:shd w:val="clear" '
                           f'w:color="auto" w:fill="{fill}"/><w:vAlign w:val="center"/></w:tcPr>' +
                           paragraph(value, 'TableHead' if n == 0 else 'TableCell',
                                     bold=n - 1 in emphasize and n > 0, center=i > 0) + '</w:tc>')
            out.append('</w:tr>')
        self.content.append(''.join((*out, '</w:tbl>')))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        styles = [
            style('Normal', 'Normal', size=21 if self.compact else 22, after=80 if self.compact else 150,
                  line=278 if self.compact else 322),
            style('Title', 'Title', size=40 if self.compact else 44, after=170, bold=True, line=273),
            style('Subtitle', 'Subtitle', size=20, after=220, color='45636E'),
            style('Heading1', 'heading 1', size=26 if self.compact else 30, before=180, after=80,
                  color='0A5862', bold=True, level=0),
            style('Heading2', 'heading 2', size=24, before=140, after=65, color='245668', bold=True, level=1),
            style('Caption', 'Caption', size=19, before=85, after=110, line=277, color='45636E'),
            style('Reference', 'Reference', size=19, after=110, line=277),
            style('TableHead', 'Table header', size=18, line=241, color='FFFFFF', bold=True),
            style('TableCell', 'Table body', size=18, line=241),
            style('Footer', 'Footer', size=17, color='607983'),
        ]
        sections = '<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/>' \
                   '<w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1080" w:right="1040" w:bottom="1080" ' \
                   'w:left="1040" w:header="480" w:footer="480" w:gutter="0"/></w:sectPr>'
        document = (f'<w:document xmlns:w="{W}" xmlns:m="{M}" xmlns:r="{R}" xmlns:wp="{WP}" '
                    f'xmlns:a="{DRAW}" xmlns:pic="{PIC}"><w:body>{"".join(self.content)}{sections}</w:body></w:document>')
        types = '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' \
                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' \
                '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
        for name, mime in [('document', 'document.main'), ('styles', 'styles'), ('footer1', 'footer')]:
            types += f'<Override PartName="/word/{name}.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.{mime}+xml"/>'
        types += '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>'
        root = f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{R}/officeDocument" ' \
               'Target="word/document.xml"/><Relationship Id="rId2" Type="' + PKG + \
               '/metadata/core-properties" Target="docProps/core.xml"/></Relationships>'
        relations = (f'<Relationships xmlns="{PKG}"><Relationship Id="rIdStyles" Type="{R}/styles" Target="styles.xml"/>'
                     f'<Relationship Id="rIdFooter" Type="{R}/footer" Target="footer1.xml"/>')
        for i in range(1, len(self.images) + 1):
            relations += f'<Relationship Id="rIdImage{i}" Type="{R}/image" Target="media/figure{i}.png"/>'
        relations += '</Relationships>'
        footer = (f'<w:ftr xmlns:w="{W}"><w:p><w:pPr><w:pStyle w:val="Footer"/><w:jc w:val="right"/>'
                  '</w:pPr><w:fldSimple w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>')
        core = ('<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
                'xmlns:dc="http://purl.org/dc/elements/1.1/">'
                f'<dc:title>{chars(self.title)}</dc:title><dc:language>zh-CN</dc:language></cp:coreProperties>')
        xml_files = {'[Content_Types].xml': types, '_rels/.rels': root, 'word/document.xml': document,
                     'word/_rels/document.xml.rels': relations, 'word/styles.xml': f'<w:styles xmlns:w="{W}">{"".join(styles)}</w:styles>',
                     'word/footer1.xml': footer, 'docProps/core.xml': core}
        temporary = path.with_suffix('.docx.tmp')
        with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
            for name, body in xml_files.items():
                ET.fromstring(body)
                archive.writestr(name, XML + body)
            for i, image in enumerate(self.images, 1):
                archive.write(image, f'word/media/figure{i}.png')
        with ZipFile(temporary) as archive:
            assert archive.testzip() is None
        temporary.replace(path)

