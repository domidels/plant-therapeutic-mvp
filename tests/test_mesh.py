"""MeSH synonym candidates: filtering descriptors and ranking them by PubMed yield."""
import httpx
import respx

from app.services.mesh import _natural_name, mesh_candidates
from app.services.pubmed import BASE


def test_natural_name_uninverts_preferred_term():
    assert _natural_name(["Dermatitis, Atopic", "Atopic Eczema"]) == "Atopic Dermatitis"
    assert _natural_name(["Eczema"]) == "Eczema"


def descriptor(ui, terms, trees):
    return {"ds_meshui": ui, "ds_meshterms": terms, "ds_idxlinks": [{"treenum": t} for t in trees]}


@respx.mock
async def test_mesh_candidates_filters_and_ranks(no_sleep):
    respx.get(f"{BASE}/esearch.fcgi", params={"db": "mesh"}).respond(
        json={"esearchresult": {"idlist": ["1", "2", "3", "4", "5"]}}
    )
    respx.get(f"{BASE}/esummary.fcgi").respond(
        json={
            "result": {
                # main descriptor: has "eczema" as an exact entry term
                "1": descriptor("D003876", ["Dermatitis, Atopic", "Atopic Eczema", "Eczema"], ["C17.800"]),
                "2": descriptor("D004485", ["Eczema, Dyshidrotic", "Dyshidrotic Eczema"], ["C17.800"]),
                "3": descriptor("D999999", ["Eczema Herpeticum Vaccine"], ["D20.215"]),  # drug tree → dropped
                "4": descriptor("C000001", ["Eczema Supplementary"], ["C17.800"]),  # not a descriptor → dropped
                "5": descriptor("D000005", ["Eczematous Lesion"], ["C17.800"]),  # stem-only match → dropped
            }
        }
    )

    def count(request):
        term = request.url.params["term"]
        n = 900 if "atopic dermatitis" in term else 40
        return httpx.Response(200, json={"esearchresult": {"count": str(n)}})

    respx.get(f"{BASE}/esearch.fcgi", params={"db": "pubmed"}).mock(side_effect=count)

    found = await mesh_candidates("eczema")

    assert [c.name for c in found] == ["atopic dermatitis", "dyshidrotic eczema"]
    assert found[0].count == 900 and found[0].is_main
    assert not found[1].is_main


@respx.mock
async def test_mesh_candidates_no_hit(no_sleep):
    respx.get(f"{BASE}/esearch.fcgi").respond(json={"esearchresult": {"idlist": []}})
    assert await mesh_candidates("qwertyuiop") == []


async def test_mesh_candidates_blank_term():
    assert await mesh_candidates("  ") == []
