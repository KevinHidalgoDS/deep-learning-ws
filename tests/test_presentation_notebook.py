"""Valida la estructura Reveal.js de notebooks/03_presentacion.ipynb."""

from pathlib import Path

import nbformat
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "03_presentacion.ipynb"
VALID_SLIDE_TYPES = {"slide", "subslide", "fragment", "skip", "notes", "-"}


@pytest.fixture(scope="module")
def notebook():
    return nbformat.read(NOTEBOOK, as_version=4)


def slide_type(cell):
    return cell.metadata.get("slideshow", {}).get("slide_type")


def test_notebook_valido(notebook):
    nbformat.validate(notebook)


def test_todas_las_celdas_tienen_slide_type_valido(notebook):
    assert all(slide_type(c) in VALID_SLIDE_TYPES for c in notebook.cells)


def test_ocho_secciones_principales(notebook):
    titulos = [
        c.source.splitlines()[0]
        for c in notebook.cells
        if c.cell_type == "markdown" and slide_type(c) == "slide" and c.source.startswith("# ")
    ]
    numerados = [t for t in titulos if t[2:3].isdigit()]
    assert len(numerados) == 8


def test_escenas_como_fragment(notebook):
    for nombre in ("Escena1_Forget", "Escena2_Input", "Escena3_Output"):
        celdas = [c for c in notebook.cells if nombre in c.source or nombre in c.metadata.get("tags", [])]
        assert celdas and all(slide_type(c) in {"fragment", "skip"} for c in celdas), nombre


def test_config_y_utilidades_ocultas(notebook):
    assert any(c.cell_type == "code" and "PRESENTATION_CFG" in c.source and slide_type(c) == "skip" for c in notebook.cells)
    assert any(c.cell_type == "code" and "def describe_architecture" in c.source and slide_type(c) == "skip" for c in notebook.cells)


def test_celdas_visibles_con_notas(notebook):
    visibles = [c for c in notebook.cells if c.cell_type == "markdown" and slide_type(c) != "skip"]
    sin_notas = [c.source[:40] for c in visibles if '<aside class="notes">' not in c.source]
    assert not sin_notas, sin_notas


def test_codigo_visible_sin_fuente_en_exportacion(notebook):
    for c in notebook.cells:
        if c.cell_type == "code" and slide_type(c) != "skip":
            assert c.metadata.get("transient", {}).get("remove_source") is True
