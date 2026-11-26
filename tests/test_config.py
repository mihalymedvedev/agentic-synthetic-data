from agentic_synth.config import generators, load_registry


def test_generators_have_roles_and_cli():
    gens = generators()
    assert {"z-image-turbo", "flux3-klein"} <= set(gens)
    assert gens["z-image-turbo"].role == "free"
    assert gens["flux3-klein"].role == "layout"
    assert all(g.cli.startswith("mflux-generate-") for g in gens.values())


def test_registry_lists_judge_and_labeler():
    reg = load_registry()
    assert reg["vlm"]["judge"]["hf_repo"]
    assert reg["labeler"]["owlv2"]["hf_repo"]
