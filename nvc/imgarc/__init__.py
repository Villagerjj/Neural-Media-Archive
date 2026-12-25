"""imgarc: the lossless image tier of the media archive (specification: spec_imgarc.txt, 2026-10-08)."""
from .fence import ImgArcError, NotFound, Missing, Damaged, Refused
from .archive import Archive, TimeCap
