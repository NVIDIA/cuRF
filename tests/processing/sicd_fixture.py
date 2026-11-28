# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build sparse SICD container fixtures for native API tests without external tooling."""

import struct
import sys
from pathlib import Path


def records(names):
    """Emit structural placeholder elements for fields outside these transport tests."""
    return "".join(f"<{name}>0</{name}>" for name in names.split())


def write_fixture(path, rows, columns):
    """Write a structural NITF fixture with a recognizable complex sample."""
    coa = records(
        "SCPTime ARPPos ARPVel ARPAcc TwistAng SlopeAng AzimAng LayoverAng SideOfTrack "
        "SlantRange GroundRange DopplerConeAng GrazeAng IncidenceAng"
    )
    axis = "<UVectECF><X>{}</X><Y>{}</Y><Z>{}</Z></UVectECF><SS>1</SS><Sgn>-1</Sgn>" + records(
        "ImpRespWid ImpRespBW KCtr DeltaK1 DeltaK2"
    )
    corners = "".join(
        f'<ICP index="{key}"><Lat>{lat}</Lat><Lon>{lon}</Lon></ICP>'
        for key, lat, lon in [
            ("1:FRFC", 0, 0),
            ("2:FRLC", 0, 1),
            ("3:LRLC", 1, 1),
            ("4:LRFC", 1, 0),
        ]
    )
    dimensions = f"<NumRows>{rows}</NumRows><NumCols>{columns}</NumCols>"
    valid = "".join(
        f'<Vertex index="{index}"><Row>{row}</Row><Col>{column}</Col></Vertex>'
        for index, (row, column) in enumerate(((5, 5), (5, 35), (35, 35), (35, 5)), 1)
    )

    formation = records(
        "RcvChanProc TxRcvPolarizationProc TStartProc TEndProc TxFrequencyProc "
        "ImageFormAlgo STBeamComp ImageBeamComp AzAutofocus RgAutofocus"
    )
    xml = (
        '<SICD xmlns="urn:SICD:1.3.0">'
        "<CollectionInfo>"
        + records("CollectorName CoreName RadarMode Classification")
        + "</CollectionInfo>"
        f"<ImageData><PixelType>RE32F_IM32F</PixelType>{dimensions}"
        "<FirstRow>0</FirstRow><FirstCol>0</FirstCol>"
        f"<FullImage>{dimensions}</FullImage><SCPPixel><Row>0</Row><Col>0</Col></SCPPixel>"
        f'<ValidData size="4">{valid}</ValidData>'
        "</ImageData><GeoData><EarthModel>WGS_84</EarthModel><SCP>"
        "<ECF><X>6378137</X><Y>0</Y><Z>0</Z></ECF><LLH/></SCP>"
        f"<ImageCorners>{corners}</ImageCorners></GeoData>"
        "<Grid><ImagePlane>GROUND</ImagePlane><Type>PLANE</Type><TimeCOAPoly/>"
        f"<Row>{axis.format(0, 0, 1)}</Row><Col>{axis.format(0, 1, 0)}</Col></Grid>"
        "<Timeline><CollectStart>2026-01-01T00:00:00Z</CollectStart>"
        "<CollectDuration>1</CollectDuration></Timeline><Position><ARPPoly/></Position>"
        "<RadarCollection><TxFrequency/><TxPolarization>V</TxPolarization>"
        "<RcvChannels/></RadarCollection>"
        f"<ImageFormation>{formation}</ImageFormation><SCPCOA>{coa}</SCPCOA></SICD>"
    ).encode()
    date = "20260101000000"
    security = "U" + " " * 166
    width = columns if columns <= 8192 else 0
    height = rows if rows <= 8192 else 0
    geo = "000000N0000000E000000N0010000E010000N0010000E010000N0000000E"
    image = (
        f"IM{'SICD001':10}{date}{'':17}{'':80}{security}0{'TEST':42}"
        f"{rows:08}{columns:08}R  NODISPLYSAR     32RG{geo}"
        f"0NC2  I     N   0  Q     N   00P00010001{width:04}{height:04}"
        "3200100000000000001.0 0000000000"
    ).encode()
    des = (
        f"DE{'XML_DATA_CONTENT':25}01{security}077399999{'XML':8}"
        f"{'2026-01-01T00:00:00Z':20}{'':40}"
        f"{'SICD Volume 1 Design & Implementation Description Document':60}"
        f"{'1.3.0':10}{'2021-11-30T00:00:00Z':20}{'urn:SICD:1.3.0':120}{'':490}"
    ).encode()
    pixel_bytes = rows * columns * 8
    table = (
        f"001{len(image):06}{pixel_bytes:010}000000000001{len(des):04}{len(xml):09}0000000000000"
    )
    total = 360 + len(table) + len(image) + pixel_bytes + len(des) + len(xml)
    level = "09" if not width or not height else "03"
    file_header = (
        f"NITF02.10{level}BF01{'TEST':10}{date}{'':80}{security}00000000000"
        f"\0\0\0{'':24}{'':18}{total:012}{360 + len(table):06}{table}"
    ).encode()
    with path.open("wb") as stream:
        stream.write(file_header)
        stream.write(image)
        start = stream.tell()
        stream.seek(start + (25 * columns + 31) * 8)
        stream.write(struct.pack(">ff", 3.25, -2.5))
        stream.seek(start + pixel_bytes)
        stream.write(des)
        stream.write(xml)


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    write_fixture(output / "native.nitf", 64, 128)
    for width in (9000, 10000):
        write_fixture(output / f"wide-{width}.nitf", 64, width)
