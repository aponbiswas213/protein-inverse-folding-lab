"""Example payloads (lysozyme P00698 mature chain) — validated by tests."""
from .models import *

def P(status="measured", source="AlphaFoldDB", **kw):
    return Provenance(source=source, status=status, **kw)

EXAMPLES = [
    ProteinStructure(protein_id="P00698", provenance=P(model="AF-P00698-F1"),
                     length=129, mean_plddt=95.0, signal_peptide_trimmed=True),
    ResidueFeatures(protein_id="P00698", provenance=P(), position=35, wildtype="E",
                    plddt=98.0, neighbors10=20, rsa=0.05, interface=True),
    SequenceProbabilities(protein_id="P00698", provenance=P(model="ProteinMPNN v_48_020"),
                          position=35, probabilities={"E": 0.766, "D": 0.120, "Q": 0.060, "A": 0.054},
                          top_aa="E", confidence=0.90, stratum="core"),
    BindingContext(protein_id="P00698", provenance=P(source="RCSB-PDB"),
                   ligand_id="NAG", condition="ligand_on", interface_positions=[35, 52]),
    MutationEffect(protein_id="P00698", provenance=P(status="trained", model="L3 ridge stability head",
                                                     dataset="Tsuboyama 2023", dataset_size="238,203 mutations"),
                   position=35, wildtype="E", mutant="A", mpnn_logodds=-2.7,
                   ddg_kcal_mol=1.23, neighbors10=20),
    EnvironmentContext(protein_id="P00698", provenance=P(status="null"),
                       organism="Gallus gallus", topt_c=41.0, compartment="secreted",
                       adapter_lambda=0.0),
    OmicsContext(protein_id="P00698", provenance=P(status="prototype"),
                 localization="secreted", host_organism="Escherichia coli",
                 codon_adaptation=0.951, pause_sites_preserved="4/7",
                 substitute_ratio=1.0, discrimination_factor=12.9,
                 proofreading_efficiency=0.95),
    MacroscopicEffect(protein_id="P00698", provenance=P(status="prototype"),
                      position=56, wildtype="I", mutant="T",
                      aggregation_propensity_delta=-0.076, exposure=0.9,
                      coupled_aggregation_delta=0.423, lof_composite=0.719),
    DesignedProtein(protein_id="P00698", provenance=P(model="ProteinMPNN v_48_020"),
                    design_id="P00698-design-001", parent_protein_id="P00698",
                    sequence="KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
                    design_method="proteinmpnn_sample", sampling_temperature=0.1,
                    fixed_positions=[35, 52], native_recovery=0.574,
                    warnings=["Backbone inherited from AlphaFold prediction; not experimentally validated."]),
]
