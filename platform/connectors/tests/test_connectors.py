"""Run: cd platform && python -m connectors.tests.test_connectors"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from connectors.models import validate_payload, ConnectorValidationError
from connectors.examples import EXAMPLES

HERE = os.path.dirname(os.path.abspath(__file__))

def expect_fail(payload, why):
    try:
        validate_payload(payload)
    except ConnectorValidationError:
        print(f"  ok (rejected: {why})"); return
    raise AssertionError(f"should have rejected: {why}")

def main():
    print("positive: dataclass examples")
    for ex in EXAMPLES:
        ex.validate(); validate_payload(ex.to_dict())
        print(f"  ok {ex.message_type}")
    print("positive: example JSON files vs JSON Schema")
    try:
        import jsonschema
    except ImportError:
        jsonschema = None; print("  jsonschema not installed, skipping schema check")
    for ex in EXAMPLES:
        payload = json.load(open(os.path.join(HERE, "..", "examples", f"{ex.message_type}.json")))
        validate_payload(payload)
        if jsonschema:
            schema = json.load(open(os.path.join(HERE, "..", "schemas", f"{ex.message_type}.schema.json")))
            jsonschema.validate(payload, schema)
        print(f"  ok {ex.message_type}.json")
    print("negative controls")
    base = EXAMPLES[2].to_dict()
    bad = dict(base); bad["coding_dna_sequence"] = "ATGGCT"; expect_fail(bad, "coding DNA leakage")
    bad = dict(base); bad["probabilities"] = {"E": 0.5}; expect_fail(bad, "probabilities do not sum to 1")
    bad = EXAMPLES[4].to_dict(); bad["ddg_sign_convention"] = "positive_stabilising"
    expect_fail(bad, "wrong ddG sign convention")
    bad = EXAMPLES[5].to_dict(); bad["compartment"] = "cytosol"; bad["ph"] = 2.0
    expect_fail(bad, "external pH applied to cytosol")
    bad = EXAMPLES[7].to_dict(); bad["clinical_claim"] = True; expect_fail(bad, "clinical claim")
    bad = dict(base); bad["schema_version"] = "0.9.0"; expect_fail(bad, "old schema version")
    print("ALL CONNECTOR TESTS PASSED")

if __name__ == "__main__":
    main()
